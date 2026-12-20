"""Recheck the original, sealed DEV emissions without rerunning either search."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .. import allowlist, panel_a, verifier
from ..blocks import Block, STRATA
from ..road import Road


RECEIPT = (allowlist.DATA.parent / "workflow/03_diagnosis/batch_001_gate0-tm-build"
           / "hpc_receipt_20261220T191651Z_full")
DIGESTS = {
    "lock.json": "ede786676e326f3cfdedfe4ed6e27de2430970681784faa37e725c91d035f891",
    "report.json": "6007e197596862303903f649cb966cde19ffac067770c9acb58b3f7ce3b9fd7c",
}


def _read(directory, name):
    raw = (Path(directory) / name).read_bytes()
    if sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError("Gate 0 digest mismatch for " + name)
    return json.loads(raw)


def frozen_blocks(directory=RECEIPT):
    """Restore the exact assignment using only pre-search metadata and sealed roads."""
    lock = _read(directory, "lock.json")
    if lock["input"] != allowlist.manifest() or lock["manifest_sha256"] != allowlist.MANIFEST_SHA256:
        raise allowlist.FirewallError("unrecognized Gate 0 input")
    roots = {r["token"]: r for r in allowlist.load_roots()}
    blocks = []
    for spec in lock["allocation"]:
        root = roots[spec["token"]]
        if root["parent_trip"] != spec["parent"] or root["timepoint"] != spec["timepoint"]:
            raise ValueError("donor mismatch")
        road = Road.from_root(root).index()
        block = Block(spec["token"], spec["parent"], spec["stratum"], road,
                      spec["s0"], spec["speed"], spec["side"], spec["width"], spec["follower"],
                      tuple(map(tuple, spec["box"])), spec["log_name"], spec["timepoint"],
                      tuple(spec["curvature"]), tuple(spec["operating_point"]))
        if json.loads(json.dumps(block.lock())) != spec:
            raise ValueError("inconsistent geometry for " + block.token)
        blocks.append(block)
    slots = Counter((b.parent, b.stratum) for b in blocks)
    if len({b.token for b in blocks}) != 500 or len(slots) != 100 or set(slots.values()) != {5}:
        raise ValueError("incomplete allocation")
    return blocks


def _recheck(items, expected):
    failures = []
    counts = Counter()
    calls = verifier.counts()
    for block, eta, witness, query in items:
        counts[STRATA[block.stratum]] += 1
        result = verifier.audit_witness(block, eta, witness, calls, query)
        if result.status != verifier.Status.VERIFIED:
            failures.append(dict(token=block.token, status=result.status, reason=result.reason))
    total = sum(counts.values())
    if total != expected:
        raise ValueError("unexpected number of stored witnesses")
    return dict(total=total, passed=total-len(failures), failed=len(failures),
                failures=failures, by_stratum=dict(counts), calls=calls)


def reaudit(directory=RECEIPT, blocks=None):
    if blocks is None:
        blocks = frozen_blocks(directory)
    report = _read(directory, "report.json")
    panel = report["panel_a"]["strata"]
    synthetic = ((panel_a.fixture(kind, r["fixture"]["index"]), r["eta"], r["witness"], r["query"])
                 for kind, name in enumerate(STRATA) for r in panel[name]["ledger"]
                 if r["status"] == "VERIFIED")
    rows = report["panel_b"]["records"]["T"]
    if [r["token"] for r in rows] != [b.token for b in blocks]:
        raise ValueError("different donor allocation")
    mapped = ((b, s["eta"], s["witness"], s["attempts"][-1]["query"])
              for b, r in zip(blocks, rows) if r["entered"] for s in (r["search"],))
    return dict(panel_a=_recheck(synthetic, 1990), arm_T=_recheck(mapped, 478))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=RECEIPT)
    print(json.dumps(reaudit(parser.parse_args().directory), indent=2))
