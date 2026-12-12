"""Lossless *post-generation* codecs on the exposed validation trajectories.

All sizes include a one-byte opcode. References pay a 32-byte parent digest.
Only the structural codec receives the previous verifier's prefix. Other
encoders inspect the bytes to transmit, as an ordinary text editor would.
This is neither prospective generation nor a token or billing estimate.
"""
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import struct

from .refutation_replay import ARMS, PILOT

MODES = ("full", "structural", "line_prefix", "line_edits")


def encode(mode, old, new, prefix=""):
    if mode not in MODES:
        raise ValueError(mode)
    full = b"F" + new.encode()
    if mode == "full":
        return full
    base = sha256(old.encode()).digest()
    if mode == "structural":
        if not prefix or not old.startswith(prefix) or not (new == prefix or new.startswith(prefix + "\n")):
            return full
        patch = b"S" + base + struct.pack(">I", len(prefix.encode())) + new[len(prefix):].encode()
    else:
        before, after = (text.splitlines(keepends=True) for text in (old, new))
        if mode == "line_prefix":
            count = 0
            for x, y in zip(before, after):
                if x != y:
                    break
                count += 1
            patch = b"P" + base + struct.pack(">I", count) + "".join(after[count:]).encode()
        else:
            ops = SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
            edits = [[i, j, "".join(after[k:l])] for kind, i, j, k, l in ops if kind != "equal"]
            patch = b"D" + base + json.dumps(edits, ensure_ascii=False, separators=(",", ":")).encode()
    return patch if len(patch) < len(full) else full


def decode(old, packet):
    kind = packet[:1]
    if kind == b"F":
        return packet[1:].decode()
    raw = old.encode()
    if sha256(raw).digest() != packet[1:33]:
        raise ValueError("wrong parent")
    lines = old.splitlines(keepends=True)
    if kind in (b"S", b"P"):
        count, = struct.unpack(">I", packet[33:37])
        source = raw if kind == b"S" else lines
        if count > len(source):
            raise ValueError("prefix beyond parent")
        head = raw[:count].decode() if kind == b"S" else "".join(lines[:count])
        return head + packet[37:].decode()
    if kind != b"D":
        raise ValueError("unknown operation")
    start, parts = 0, []
    for i, j, insertion in json.loads(packet[33:]):
        if not start <= i <= j <= len(lines):
            raise ValueError("invalid edit span")
        parts.extend([*lines[start:i], insertion])
        start = j
    return "".join(parts + lines[start:])


def compare(a, b):
    old, new = a["proof_body"], b["proof_body"]
    prefix = a["verification"]["verified_prefix"]
    if not old.startswith(prefix):
        raise ValueError("unbound historical prefix")
    sizes, used = {}, {}
    for mode in MODES:
        packet = encode(mode, old, new, prefix)
        if decode(old, packet) != new:
            raise ValueError("roundtrip failure")
        if packet[:1] != b"F":
            try:
                decode(old + " ", packet)
            except ValueError:
                pass
            else:
                raise ValueError("wrong parent accepted")
        sizes[mode], used[mode] = len(packet), chr(packet[0])
    return dict(after=a["turn"], has_anchor=bool(prefix), solved=b["verification"]["proved"],
                sizes=sizes, modes=used)


def summarize(rows):
    total = {m: sum(r["sizes"][m] for r in rows) for m in MODES}
    diff = [r["sizes"]["structural"] - r["sizes"]["line_edits"] for r in rows]
    return dict(events=len(rows), wire_bytes=total,
                theorem_macro_saving={m: mean(1 - sum(r["sizes"][m] for r in rows if r["id"] == key) /
                    sum(r["sizes"]["full"] for r in rows if r["id"] == key)
                    for key in sorted({r["id"] for r in rows})) for m in MODES} if rows else {},
                restarts={m: sum(r["modes"][m] == "F" for r in rows) for m in MODES[1:]},
                structural_vs_edits=[sum(x < 0 for x in diff), diff.count(0), sum(x > 0 for x in diff)])


def replay():
    manifest = next(PILOT.parents[1].glob("03_diagnosis/batch_001*/lean_replay.json"))
    receipts = json.loads(manifest.read_text())["sha256"]["receipts"]
    rows, first = [], Counter()
    for rel, digest in sorted(receipts.items()):
        raw = (PILOT / rel).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("changed pilot")
        record = json.loads(raw)
        arm = record["arm"]
        attempts = record["attempts"]
        first[arm] += len(encode("full", "", attempts[0]["proof_body"]))
        rows.extend(dict(arm=arm, id=record["theorem_id"], **compare(a, b))
                    for a, b in zip(attempts, attempts[1:]))
    paired = set.intersection(*({(r["id"], r["after"]) for r in rows if r["arm"] == a and r["has_anchor"]}
                                for a in ARMS))
    result = {}
    for arm in ARMS:
        events = [r for r in rows if r["arm"] == arm]
        result[arm] = dict(first_turn_wire_bytes=first[arm], all=summarize(events),
                           paired=summarize([r for r in events if (r["id"], r["after"]) in paired]),
                           anchor=summarize([r for r in events if r["has_anchor"]]))
    return dict(mode="exposed_post_generation", trajectories=len(receipts),
                paired=sorted(paired), summary=result, events=rows)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
