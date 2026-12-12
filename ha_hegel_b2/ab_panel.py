"""Frozen validation blocks for independent cross-task memory and local repair."""
from hashlib import sha256
import json
from pathlib import Path

from . import cohort, doctrine_tree as dt, local_retry, paired
from .checkpoint import digest
from .cli_client import AB_EFFORT, AB_MODEL, ACCOUNT
from .runner import _prompt

PANEL = Path(__file__).with_name("ab_panel.json")
PANEL_SHA = "86eca428d96f008444697c2b43cafcae304e997a60c580987f55bb73135c592d"
ARMS = ("M0R0", "M0R1", "M1R1", "M1R0")
HEADER = "\n\nExamples from earlier verified proofs (may not apply here):"
TURNS = 4
N = 10


def fingerprint(text):
    return sha256(text.encode()).hexdigest()


def orders(ids):
    # Williams order. The two surplus sequences complement both binary factors.
    if len(set(ids)) != N or len(ids) != N:
        raise ValueError("Expected ten unique validation IDs")
    ranked = sorted(ids, key=lambda k: fingerprint("B2-R38/order/"+k))
    return {k: [ARMS[(offset+j) % 4] for j in (0, 1, 3, 2)]
            for k, offset in zip(ranked, [0, 1, 2, 3]*2+[0, 2], strict=True)}


def history_lines(tree, bank, row):
    from .pair_history import proposal
    hints, ranked = proposal(tree, bank, row)
    lines = [h for h in hints if h.startswith(("Verified tactic sequence: ", "Worked in Lean v4.15: "))]
    label = None
    if ranked:
        name, overlap, source = ranked[0]
        label = dict(name=name, overlap=overlap, source=source)
        lines.insert(0, f"Prior proof used `{name}`")
    return list(dict.fromkeys(lines))[:8], label


def suffix(lines, first):
    text = ""
    for line in lines:
        if not line or "\n" in line or "\r" in line:
            raise ValueError("Expected a single complete history line")
        longer = (text or HEADER)+"\n"+line
        if len(longer.encode()) <= (480 if first else 270):
            text = longer
    return text


def prompt(row, target, arm, attempts):
    """Replay only this trajectory. Append memory *after* rendering all local evidence."""
    if arm not in ARMS or row["id"] != target["id"] or digest(row) != target["sha256"]:
        raise ValueError("Unexpected arm or task")
    tree, profile, prefix = dt.DoctrineTree(), [], dt.VerifiedPrefix()
    for a in attempts:
        result = dt.LeanVerifyResult(**a["verification"])
        if result.proved:
            raise ValueError("Continuation after success")
        profile = dt.diagnose_lean_cliffs(tree, result, row["domain_tags"])
        prefix = dt.preserve_milestones(prefix, a["proof_body"], result)
    local = dt.render_aligned_hegel_state(tree, profile, prefix, [])
    text = _prompt(row, local, attempts[-1] if attempts else None)
    if prefix.body and prefix.body not in local:
        text += "\n\nFull retained Lean prefix:\n"+prefix.body
    if arm.startswith("M1"):
        text += suffix(target["lines"], not attempts)
    return text


def build_manifest():
    from .pair_history import history
    from .temporal_lemma import prepare
    from .validation_transfer import eligible
    old, legacy = paired.load()
    if paired.build_manifest() != legacy:
        raise ValueError("Prior validation manifest changed")
    pilot, _, _, receipts = prepare()
    ordered = eligible(cohort.load_validation(), pilot)
    if [x["id"] for x in old] != [x["id"] for x in ordered[48:68]]:
        raise ValueError("Prior selection changed")
    rows = ordered[68:78]
    excluded = pilot+ordered[:68]
    for key in ("id", "name"):
        ids = {x[key] for x in rows}
        if len(ids) != N or ids.intersection(x[key] for x in excluded):
            raise ValueError("Panel overlap")
    order = orders([r["id"] for r in rows])
    tree, bank = history()
    targets = []
    for row in rows:
        hints, name = history_lines(tree, bank, row)
        t = dict(id=row["id"], sha256=digest(row), order=order[row["id"]], lines=hints, named=name)
        t["first"] = {arm: fingerprint(prompt(row, t, arm, [])) for arm in ARMS}
        targets.append(t)
    return dict(design="B2-memory-repair-astra-v2", cache=legacy["cache"], prior=paired.PANEL_SHA,
                excluded=digest([r["id"] for r in excluded]), pilot_receipts=digest(receipts),
                library=legacy["library"], catalogue=local_retry.CATALOGUE, targets=targets,
                calls=N*len(ARMS)*TURNS, turns=TURNS, effort=AB_EFFORT, model=AB_MODEL, account=ACCOUNT)


def load():
    spec = json.loads(PANEL.read_text(encoding="utf-8"))
    if (digest(spec) != PANEL_SHA or spec["calls"] != 160 or spec["turns"] != TURNS
            or (spec["model"], spec["effort"], spec["account"]) != (AB_MODEL, AB_EFFORT, ACCOUNT)
            or spec["catalogue"] != local_retry.CATALOGUE or spec["prior"] != paired.PANEL_SHA
            or sha256(cohort.CACHE_PATH.read_bytes()).hexdigest() != spec["cache"]):
        raise ValueError("Frozen campaign inputs changed")
    expected = orders([t["id"] for t in spec["targets"]])
    rows = {r["id"]: r for r in cohort.load_validation()}
    selected = []
    for t in spec["targets"]:
        row = rows[t["id"]]
        if t["order"] != expected[t["id"]] or set(t["order"]) != set(ARMS):
            raise ValueError("Incorrect arm order")
        if any(fingerprint(prompt(row, t, arm, [])) != t["first"][arm] for arm in ARMS):
            raise ValueError("First prompt mismatch")
        selected.append(row)
    return selected, spec
