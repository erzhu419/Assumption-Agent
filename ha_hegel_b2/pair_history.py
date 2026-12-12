"""Derive possible contrasts solely from archived feedback, before any new response."""
from collections import Counter
import json
from pathlib import Path
import sys

from .checkpoint import write_json
from . import doctrine_tree as dt
from .exposure_audit import HEADER, visible
from .named_transfer import pack, rank
from .pair_panel import panel
from .proof_dependencies import histories
from .typed_retrieval import R17, FILES, digest

ROSTER_HASH = "b3ba69aa3b03581afc4a4376cf701ca7195801b06351eff5a5bd8dcc1283ce27"


def history():
    source = (R17/"library.json").read_text()
    if digest(source) != FILES["library"]:
        raise ValueError("Unrecognized proof library")
    lib = json.loads(source)
    tree, bank = dt.DoctrineTree(), []
    for i, (row, record) in enumerate(histories(), 1):
        tags = row["domain_tags"]
        if dt.project_wormhole(tree, tags) != record["wormhole_priors"]:
            raise ValueError("Mismatched historical state")
        for step in record["attempts"]:
            result = dt.LeanVerifyResult(**step["verification"])
            dt.diagnose_lean_cliffs(tree, result, tags)
        dt.record_theorem_outcome(tree, tags, result, step["proof_body"])
        if result.proved:
            bank.extend((i, tags, n) for n in lib[str(i)]["theorems"])
    if len(set(n for _, _, n in bank)) != 139 or tree.current_cliffs:
        raise ValueError("Incomplete historical bank")
    return tree, bank


def proposal(tree, bank, row):
    hints = dt.project_wormhole(tree, row["domain_tags"])
    ranked = rank(bank, row, 21)
    return hints, ranked


def evaluate_hint(hints, ranked, cap):
    doctrine = dt._clip(HEADER+"\n".join(hints), cap) if hints else ""
    full, partial = visible(doctrine, hints)
    out, inserted = pack(doctrine, hints, ranked, cap, "spare")
    if not out.startswith(doctrine) or len(out.encode()) > cap:
        raise ValueError("Displacement or overrun")
    reason = ("no_match" if not ranked else "no_context" if not hints else
              "full_slots" if len(hints) == 8 else "clipped" if len(full) < len(hints)
              else "full_bytes" if not inserted else "delivered")
    return dict(old_bytes=len(doctrine.encode()), new_bytes=len(out.encode()), delivered=inserted,
                reason=reason, complete=len(full), partial=bool(partial))


def check_panel(dest):
    rows, freeze = panel()
    roster = dest/"roster.json"
    if digest(roster.read_text()) != ROSTER_HASH or freeze != json.loads(roster.read_text()):
        raise ValueError("Roster drift")
    tree, bank = history()
    result = []
    for row in rows:
        hints, ranked = proposal(tree, bank, row)
        result.append(dict(id=row["id"], hints=len(hints), candidates=len(ranked),
                           first=evaluate_hint(hints, ranked, 480),
                           reduced=evaluate_hint(hints, ranked, 270)))
    totals = {mode: dict(Counter(r[mode]["reason"] for r in result)) for mode in ("first","reduced")}
    write_json(dest/"capacity.json", dict(totals=totals, rows=result))
    return totals


if __name__ == "__main__":
    print(check_panel(Path(sys.argv[1])))
