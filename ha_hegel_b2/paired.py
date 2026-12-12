"""Frozen validation pairs. Rebuilding requires archived receipts, running does not."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from . import cohort, doctrine_tree as dt
from .checkpoint import digest
from .paired_stats import ARMS, BASE, NAMED

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "7d7aebf94a6458718a83e43989cee036e66d21d5"
MANIFEST = Path(__file__).with_name("paired_panel.json")
LIVE_DIR = ROOT/"workflow/01_b2_pilot/paired_v1/live"
PANEL_SHA = "9fdef85307919fd53e8806e5f9b8d264ed1227648f8cfdfe319d32c4f52046d3"


def corrected(row):
    if row["id"] != "exercise_6_7":
        return row
    if digest(row) != "83cd930a9dd36b078b8cd057f87d5dd9fc74fe31ad869b621a3469400ce80131":
        raise ValueError("Unexpected notation repair input")
    return dict(row, header=row["header"] + "\nopen scoped InnerProductSpace\n")


def _sha(text):
    return sha256(text.encode()).hexdigest()


def build_manifest():
    from .pair_history import FILES, ROSTER_HASH, history, panel, proposal
    from .runner import _prompt

    rows, roster = panel()
    if _sha(json.dumps(roster, ensure_ascii=False, indent=2)+"\n") != ROSTER_HASH:
        raise ValueError("Panel drift")
    tree, bank = history()
    targets = []
    for raw in rows:
        row = corrected(raw)
        hints, ranked = proposal(tree, bank, row)
        name, score, source = ranked[0] if ranked else ("", 0, None)
        line = f"\nPrior proof used `{name}`" if name else ""
        if len(line.encode()) > 64:
            raise ValueError("Over-budget name")
        doctrine = dt.render_aligned_hegel_state(tree, [], dt.VerifiedPrefix(), hints)
        prompt = _prompt(row, doctrine, None)
        targets.append(dict(id=row["id"], raw_sha256=digest(raw), sha256=digest(row),
                            hints=hints, name=name, overlap=score, pilot_source=source, line=line,
                            first={BASE: _sha(prompt), NAMED: _sha(prompt+line)}))
    for exposed, size in ((True, 12), (False, 8)):
        subset = [t for t in targets if bool(t["line"]) == exposed]
        if len(subset) != size:
            raise ValueError("Unexpected exposure count")
        subset.sort(key=lambda t: _sha("B2-R21/order/"+t["id"]))
        for i, target in enumerate(subset):
            target["order"] = list(ARMS if i % 2 == 0 else reversed(ARMS))
    return dict(design="fixed-history-name-v1", cache=roster["cache"], roster=ROSTER_HASH,
                pilot_receipts=roster["pilot_receipts"], library=FILES["library"], targets=targets)


def load():
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if digest(spec) != PANEL_SHA:
        raise ValueError("Unrecognized paired design")
    if sha256(cohort.CACHE_PATH.read_bytes()).hexdigest() != spec["cache"]:
        raise ValueError("Validation cache drift")
    rows = {r["id"]: r for r in cohort.load_validation()}
    selected = []
    for target in spec["targets"]:
        row = rows[target["id"]]
        if digest(row) != target["raw_sha256"] or digest(corrected(row)) != target["sha256"]:
            raise ValueError("Paired statement drift")
        selected.append(corrected(row))
    return selected, spec


def bind_campaign(directory):
    if directory.absolute() != LIVE_DIR or directory.resolve() != LIVE_DIR:
        raise ValueError(f"Single paired campaign requires --out-dir {LIVE_DIR}")


def require_review():
    """Use the project controller for the exact clean commit before any paired CLI use."""
    def read(*args):
        return subprocess.check_output(args, cwd=ROOT, text=True).strip()

    head = read("git", "rev-parse", "HEAD")
    config = json.loads((ROOT/"workflow/relay_config.json").read_text())
    if Path(config["wsl_project_root"]) != ROOT:
        raise ValueError("Wrong campaign project root")
    if read("git", "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Paired pilot requires a clean audited checkout")
    controller = Path.home()/".aris/relay-dir/loop_controller.py"
    try:
        gate = json.loads(read(sys.executable, str(controller), "check-pre-experiment", str(ROOT),
                               "--experiment-tier", "pilot", "--base-commit", BASE_COMMIT,
                               "--accounts", "1", "--cli-threads", "1"))
    except subprocess.CalledProcessError as exc:
        raise ValueError("Paired pilot preflight refused launch") from exc
    if not (gate.get("allowed") is True and gate.get("ok") is True and
            gate.get("head_sha") == head and
            (gate.get("has_head_tier1_audit") is True or gate.get("has_head_tier2_audit") is True)):
        raise ValueError("Paired pilot requires a post-build audit on this HEAD")
    return head
