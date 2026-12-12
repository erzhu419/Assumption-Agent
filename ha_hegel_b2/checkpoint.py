"""Crash-safe receipts for one fixed cohort and protocol, with one writer."""
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def protocol(mode, arms, turns, effort, cohort, *, paired=None):
    base = Path(__file__).parent
    inputs = ("runner", "checkpoint", "cohort", "doctrine_tree", "cli_client", "lean_verifier")
    inputs += ("runtime_static", "paired", "paired_stats", "lean_preflight", "lean_box")
    return dict(schema=3, paired=paired, split="validation", mode=mode,
                arms=list(arms), turns=turns, effort=effort,
                problems=[dict(id=t["id"], sha256=digest(t)) for t in cohort],
                code={n: sha256((base/(n+".py")).read_bytes()).hexdigest() for n in inputs})


def write_json(path, value):
    serialized = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as temp:
        try:
            temp.write(serialized)
            temp.flush()
            os.fsync(temp.fileno())
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def save(path, record):
    write_json(path, {**record, "receipt_sha256": digest(record)})


def load(path, config_hash, row, arm, mode, turns):
    record = json.loads(path.read_text(encoding="utf-8"))
    signature = record.pop("receipt_sha256", None)
    if signature != digest(record):
        raise ValueError(f"Receipt digest mismatch: {path.name}")
    if record.get("pending_turn") is not None:
        raise ValueError(f"Interrupted call in {path.name}, reconcile usage before any retry")
    expected = dict(protocol_sha256=config_hash, theorem_id=row["id"], domain_tags=row["domain_tags"],
                    arm=arm, mode=mode)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Receipt identity mismatch: {path.name}")
    seq = record["attempts"]
    received = "received" in record
    if (not 1 <= len(seq)+received <= turns or any(a["turn"] != i for i, a in enumerate(seq, 1))
            or any(type(a["verification"]["proved"]) is not bool for a in seq)
            or any(a["verification"]["proved"] for a in (seq if received else seq[:-1]))):
        raise ValueError(f"Invalid receipt chronology: {path.name}")
    if received:
        data = record["received"]
        if (mode != "live" or data["turn"] != len(seq)+1
                or not isinstance(data["response"]["text"], str)):
            raise ValueError(f"Invalid received turn: {path.name}")
    return record


def arm_order(config, index):
    if config.get("paired") is None:
        return config["arms"]
    return config["paired"]["targets"][index-1]["order"]


@contextmanager
def locked_run(directory, config, cohort):
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = directory/"protocol.json"
        found = set(directory.glob("[0-9]*-*.json"))
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != config:
                raise ValueError("Different runner, inputs or settings. Use a separate output directory.")
        elif found or (directory/"summary.json").exists():
            raise ValueError("Legacy results lack a protocol hash. Preserve them for read-only replay.")
        else:
            write_json(manifest, config)
        signature = digest(config)
        saved = {}
        missing = False
        for i, row in enumerate(cohort, 1):
            for arm in arm_order(config, i):
                path = directory/f"{i:03d}-{arm}.json"
                if path not in found:
                    missing = True
                    continue
                if missing:
                    raise ValueError("A receipt follows an incomplete run prefix")
                found.remove(path)
                record = load(path, signature, row, arm, config["mode"], config["turns"])
                saved[path] = record
                seq = record["attempts"]
                missing = ("received" in record or
                           len(seq) < config["turns"] and not seq[-1]["verification"]["proved"])
        if found or (missing and (directory/"summary.json").exists()):
            raise ValueError("Unexpected or missing receipts")
        yield signature, saved
    finally:
        os.close(fd)
