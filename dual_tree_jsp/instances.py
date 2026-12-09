"""Benchmark boundaries, canonical identities, and independent schedule checks."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path


SEALED_TARGET_INSTANCES = frozenset({f"swv{i:02d}" for i in range(1, 21)})
SOURCE = ("ft06", *(f"ta{i:02d}" for i in range(1, 21)))
DEV = tuple(f"dmu{i:02d}" for i in range(5, 13))
DEV_SANITY = ("abz5", "abz6")
PACKAGE = Path(__file__).resolve().parent
DATA = PACKAGE.parent / "dual_tree_data"
JSPLIB = DATA / "jsplib" / "instances"
DMU = (DATA / "scheduleopt_benchmarks" / "jobshop" / "instances" / "text"
       / "DemirkolMehtaUzsoy1998")


@dataclass(frozen=True)
class JSPInstance:
    name: str
    n_jobs: int
    n_machines: int
    ops: tuple
    job_ops: tuple
    machine_ops: tuple
    dur: tuple
    machine_of: tuple
    job_of: tuple
    step_of: tuple
    sha256: str

    @property
    def n_ops(self):
        return len(self.ops)


def guard_name(name):
    if name.lower() in SEALED_TARGET_INSTANCES:
        raise RuntimeError("SEALED_TARGET_VIOLATION")


def guard_unsealed(inst):
    guard_name(inst.name)


def _canonical_rows(path):
    # The digest identifies dimensions and ordered integer machine/duration pairs.
    # It ignores comments, file names, whitespace, and decimal leading zeros.
    rows = []
    for line in Path(path).read_text(encoding="ascii").splitlines():
        fields = line.partition("#")[0].split()
        if fields:
            rows.append(tuple(map(int, fields)))
    if not rows or len(rows[0]) != 2:
        raise ValueError("expected a two-integer job-shop header")
    nj, nm = rows[0]
    if nj < 1 or nm < 1 or len(rows) != nj + 1:
        raise ValueError("invalid job count or dimensions")
    for row in rows[1:]:
        if len(row) != 2 * nm or set(row[::2]) != set(range(nm)):
            raise ValueError("expected one visit to each machine per job")
        if any(p <= 0 for p in row[1::2]):
            raise ValueError("nonpositive duration")
    canonical = "".join(" ".join(map(str, row)) + "\n" for row in rows)
    return rows, hashlib.sha256(canonical.encode("ascii")).hexdigest()


def parse_jsp_file(path, name):
    guard_name(name)
    guard_name(Path(path).resolve().stem)
    rows, digest = _canonical_rows(path)
    nj, nm = rows[0]
    ops = tuple(range(nj * nm))
    machines = tuple(m for row in rows[1:] for m in row[::2])
    return JSPInstance(
        name, nj, nm, ops, tuple(tuple(range(j*nm, (j+1)*nm)) for j in range(nj)),
        tuple(tuple(u for u in ops if machines[u] == m) for m in range(nm)),
        tuple(p for row in rows[1:] for p in row[1::2]), machines,
        tuple(u // nm for u in ops), tuple(u % nm for u in ops), digest,
    )


def load_instance(name):
    guard_name(name)
    if name in DEV:
        return parse_jsp_file(DMU / (name + ".txt"), name)
    if name in SOURCE + DEV_SANITY:
        return parse_jsp_file(JSPLIB / name, name)
    raise ValueError("unknown benchmark name")


def audit_splits():
    """Reads target data only in the hash audit. Returns aggregate target counts."""
    groups = {key: {name: load_instance(name).sha256 for name in names}
              for key, names in (("source", SOURCE), ("dev", DEV), ("dev_sanity", DEV_SANITY))}
    target = {_canonical_rows(JSPLIB / name)[1] for name in SEALED_TARGET_INSTANCES}
    members = [set(g.values()) for g in groups.values()] + [target]
    total = len(SOURCE) + len(DEV) + len(DEV_SANITY) + len(SEALED_TARGET_INSTANCES)
    if len(set.union(*members)) != total:
        raise ValueError("duplicate canonical benchmark identity")
    pinned = json.loads((PACKAGE / "split_audit.json").read_text())
    for key in ("dev", "dev_sanity"):
        if pinned[key] != groups[key]:
            raise ValueError(f"canonical {key} hash changed")
    return {**groups, "sealed_count": len(target), "cross_split_overlaps": 0}


def verify_schedule(inst, start_times, claimed_makespan):
    guard_unsealed(inst)
    def integer(x):
        return isinstance(x, Integral) and not isinstance(x, bool)
    if not integer(claimed_makespan):
        raise ValueError("makespan must be an integer")
    if isinstance(start_times, Mapping):
        if set(start_times) != set(inst.ops) or not all(integer(k) for k in start_times):
            raise ValueError("expected exactly one start per operation ID")
        starts = tuple(start_times[u] for u in inst.ops)
    else:
        try:
            starts = tuple(start_times)
        except TypeError as exc:
            raise ValueError("expected a sequence of starts") from exc
    if len(starts) != inst.n_ops or any(not integer(s) or s < 0 for s in starts):
        raise ValueError("expected a nonnegative integer start per operation")
    ends = tuple(int(starts[u]) + inst.dur[u] for u in inst.ops)
    for job in inst.job_ops:
        if any(ends[u] > starts[v] for u, v in zip(job, job[1:])):
            raise ValueError("job precedence violation")
    for machine in inst.machine_ops:
        order = sorted(machine, key=starts.__getitem__)
        if any(ends[u] > starts[v] for u, v in zip(order, order[1:])):
            raise ValueError("machine overlap")
    if max(ends) != claimed_makespan:
        raise ValueError("incorrect makespan")
    return True
