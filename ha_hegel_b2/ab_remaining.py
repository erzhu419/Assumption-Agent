"""Finish only the 29 untouched B2 cells after two interrupted M0R1 calls.

The original parent and suffix remain read-only. Hold both writer locks for
the whole run. The third directory has its own protocol and cumulative debit.
"""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path

from . import ab_continue as prior, ab_panel as panel, ab_runner as runner, checkpoint as cp
from . import cli_client, lean_preflight, lean_verifier, paired
from .ab_two_gaps import two_gap_contrasts

SUBDIR = "remaining_after_29"
SNAPSHOT = "c7836d2fd816e9f9910b6192a8c8eaa8cb66f6de729bbc994188a84681e0d626"
PROTOCOL = "16f37613cdc96edf520466aa747269ecf06e2c04a9d4224b2cf7125ca6b9dc13"
CARRIED = 29
NEW_LIMIT = 116


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _digest(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Expected a single regular file: {path.name}")
    return sha256(path.read_bytes()).hexdigest()


@contextmanager
def _locked_snapshots():
    root = paired.LIVE_DIR
    with prior._parent_lock(root) as archived:
        if not archived.is_dir():
            raise ValueError("Missing interrupted suffix")
        fd = os.open(archived, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name, expected in prior.ORIGINAL.items():
                if _digest(root/name) != expected:
                    raise ValueError("Original parent changed")
            if cp.digest({p.name: _digest(p) for p in archived.iterdir()}) != SNAPSHOT:
                raise ValueError("Interrupted suffix changed")
            dest = root.parent / SUBDIR
            if dest.resolve() != dest or dest.is_symlink():
                raise ValueError("Invalid continuation directory")
            yield archived, dest
        finally:
            os.close(fd)


def _prepare(archived):
    rows, original = panel.load()
    old = _read(archived/"protocol.json")
    if cp.digest(old) != PROTOCOL or old["paired"] != prior._amend(original)[0]:
        raise ValueError("Protocol mismatch")
    for name, expected in old["code"].items():
        if _digest(Path(__file__).with_name(name+".py")) != expected:
            raise ValueError(f"Frozen code differs: {name}")
    design = deepcopy(original)
    jobs = [(i, t, k) for i, t in enumerate(design["targets"], 1) for k in t["order"]]
    if (len(jobs) != 40 or jobs[0][2] != "M0R1" or jobs[10][2] != "M0R1"
            or jobs[10][0] != 3 or design["calls"] != 160):
        raise ValueError("Unexpected frozen order or budget")
    complete, names, ordinal = [], runner.catalogue(), 2
    for j, (i, target, arm) in enumerate(jobs[:11]):
        target["order"].remove(arm)
        if not j:
            continue
        row = rows[i-1]
        path = archived/f"{i:03d}-{arm}.json"
        if j < 10:
            rec = cp.load(path, PROTOCOL, row, arm, "live", 4)
            ordinal = runner._replay(row, target, rec, names, ordinal)
            complete.append(runner._row(rec))
            continue
        # The immutable partial receipt is deliberately not a completed row.
        rec = _read(path)
        if rec.pop("receipt_sha256") != cp.digest(rec) or rec["protocol_sha256"] != PROTOCOL:
            raise ValueError("Bad partial receipt")
        ordinal = runner._replay(row, target, rec, names, ordinal)
        seq = rec["attempts"]
        _, key = runner._key(row, target, arm, seq, ordinal)
        if (ordinal != CARRIED or rec["pending_turn"] != key["turn"] or len(seq) != 2
                or rec["pending_prompt_sha256"] != key["prompt_sha256"]
                or any(a["verification"]["proved"] for a in seq)):
            raise ValueError("Unexpected interrupted trajectory")
        fragment = dict(id=row["id"], arm=arm, ordinals=[a["ordinal"] for a in seq],
                        usage={k: sum(a["usage"][k] for a in seq) for k in cli_client.USAGE_KEYS},
                        model_seconds=sum(a["elapsed_sec"] for a in seq),
                        lean_seconds=sum(a["model_check_seconds"] + a["repair_seconds"] for a in seq),
                        wall_seconds=sum(a["wall_seconds"] for a in seq))
    if [t["order"] for t in design["targets"][:3]] != [[], [], ["M0R0"]]:
        raise ValueError("Incorrect remaining jobs")
    amendment = dict(parent=prior.ORIGINAL, snapshot=SNAPSHOT, protocol=PROTOCOL,
                     carried_charge=CARRIED, pending=[1, 29], new_call_limit=NEW_LIMIT,
                     client_timeout=prior.TIMEOUT, router_job_size="heavy")
    return rows, design, old, names, complete, fragment, amendment


def _execute(dest, config, rows, names, earlier, fragment, request, verify):
    jobs = [(dest/f"{i:03d}-{arm}.json", row, t, arm)
            for i, (row, t) in enumerate(zip(rows, config["paired"]["targets"], strict=True), 1)
            for arm in t["order"]]
    if len(jobs) != 29 or len(earlier) != 9 or len(jobs)*panel.TURNS != NEW_LIMIT:
        raise ValueError("Unexpected number of cells")
    allowed = {path.name for path, *_ in jobs} | {"protocol.json", "charged.json", "summary.json"}
    if dest.exists():
        for p in dest.iterdir():
            if p.name not in allowed:
                raise ValueError("Unexpected continuation artifact")
            _digest(p)
        if any(dest.iterdir()) and not (dest/"protocol.json").exists():
            raise ValueError("Missing continuation protocol")
    with cp.locked_run(dest, config, rows) as (sig, saved):
        charged = dest/"charged.json"
        summary = dest/"summary.json"
        count = CARRIED
        for path, row, target, arm in jobs:
            runner._key(row, target, arm, [], 1)
            if path in saved:
                count = runner._replay(row, target, saved[path], names, count+1)-1
        if saved or charged.exists():
            if not charged.exists() or cp.digest(_read(charged)) != cp.digest(dict(count=count, protocol=sig)):
                raise ValueError("Inconsistent charge ledger")
        if summary.exists() and len(saved) != len(jobs):
            raise ValueError("Incomplete run with a summary")
        values = list(earlier)
        for path, row, target, arm in jobs:
            rec = saved.get(path, dict(theorem_id=row["id"], domain_tags=row["domain_tags"],
                                      arm=arm, mode="live", protocol_sha256=sig, attempts=[]))
            seq = rec["attempts"]
            while len(seq) < panel.TURNS and not (seq and seq[-1]["verification"]["proved"]):
                if "received" not in rec:
                    count += 1
                if count > min(CARRIED + NEW_LIMIT, config["paired"]["calls"]):
                    raise ValueError("Study budget exceeded")
                runner._turn(path, rec, row, target, names, request, verify, count)
            values.append(runner._row(rec))
        analysis = two_gap_contrasts(values, [row["id"] for row in rows])
        if count != analysis["completed_calls"] + len(fragment["ordinals"]) + 2:
            raise ValueError("Unaccounted debit")
        report = dict(protocol_sha256=sig, source="live", calls=count, new_calls=count-CARRIED,
                      completed_calls=analysis["completed_calls"], carried_charge=CARRIED,
                      unresolved=[1, 29], fragment=fragment, rows=values, analysis=analysis,
                      uninterrupted_timing=False,
                      timing_scope="Observed active segments only. Excludes pending charges, "
                                   "setup, replay and abandoned work. Fragment not in complete scores.")
        if summary.exists():
            if cp.digest(_read(summary)) != cp.digest(report):
                raise ValueError("Continuation summary changed")
        else:
            cp.write_json(summary, report)
        return report


def run():
    with _locked_snapshots() as (archived, dest):
        rows, design, old, names, earlier, fragment, amendment = _prepare(archived)
        head = paired.require_review()
        lean = lean_preflight.preflight()
        runtime = cli_client.validate_cli_pin(panel.AB_EFFORT, model=panel.AB_MODEL)
        if cp.digest(lean) != cp.digest(old["lean"]) or cp.digest(runtime) != cp.digest(old["runtime"]):
            raise ValueError("Runtime differs from interrupted protocol")
        config = deepcopy(old)
        config.update(paired=design, amendment=amendment, reviewed_head=head)
        for module in ("ab_remaining", "ab_two_gaps"):
            config["code"][module] = _digest(Path(__file__).with_name(module+".py"))
        request = partial(cli_client.live_response, model=panel.AB_MODEL, timeout=prior.TIMEOUT)
        return _execute(dest, config, rows, names, earlier, fragment, request, lean_verifier.verify_proof)


if __name__ == "__main__":
    result = run()
    print(json.dumps({k: result[k] for k in ("calls", "new_calls", "protocol_sha256")}))
