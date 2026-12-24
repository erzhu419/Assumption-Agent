"""Deterministic, exposed job-shop panel with separate solver and evaluator views."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from hashlib import sha256
from itertools import product


SCHEMA_VERSION = "hegel_dual.vnext_jssp_pilot.v1"
NAMESPACE = "exposed_ceiling_pilot"
FROZEN_PILOT_MASTER_SEED = "hegel-dual-vnext-jssp-ceiling-pilot-v1-2026-12-24"
ROUTING_LAWS = ("UNIFORM_PERM", "STAGE_FORWARD", "STAGE_BIDIR")
DURATION_LAWS = ("UNIFORM_1_99", "BOTTLENECK_2X")
_BLOCKS = tuple(product(ROUTING_LAWS, DURATION_LAWS, (0, 1)))

Jobs = tuple[tuple[tuple[int, int], ...], ...]


def derive_substream_seed(
    master_seed: str, block_id: str, slot: int | str, purpose: str, *,
    namespace: str = NAMESPACE, version: str = SCHEMA_VERSION,
) -> str:
    """Prefix each field with the decimal length of its UTF-8 encoding."""
    fields = (namespace, version, block_id, slot, purpose, master_seed)
    encoded = (str(value).encode("utf-8") for value in fields)
    frames = (str(len(data)).encode("ascii") + b":" + data for data in encoded)
    return sha256(b"|".join(frames)).hexdigest()


class _Stream:
    """SHA-256 counter stream with unbiased integer draws and Fisher-Yates shuffles."""

    def __init__(self, seed: str):
        self.key = bytes.fromhex(seed)
        self.counter = 0

    def below(self, bound: int) -> int:
        limit = (1 << 256) - (1 << 256) % bound
        while True:
            digest = sha256(self.key + self.counter.to_bytes(8, "big")).digest()
            self.counter += 1
            value = int.from_bytes(digest, "big")
            if value < limit:
                return value % bound

    def shuffle(self, values: list[int]) -> None:
        for index in range(len(values) - 1, 0, -1):
            other = self.below(index + 1)
            values[index], values[other] = values[other], values[index]


def _digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class JSSPInstance:
    instance_id: str
    num_jobs: int
    num_machines: int
    horizon: int
    jobs: Jobs

    def __post_init__(self):
        if type(self.instance_id) is not str or not self.instance_id:
            raise ValueError("Expected a nonempty instance ID")
        if any(type(n) is not int or n < 1 for n in (self.num_jobs, self.num_machines)):
            raise ValueError("Expected positive integer dimensions")
        if type(self.horizon) is not int or self.horizon < 0:
            raise ValueError("Expected a nonnegative integer horizon")
        if type(self.jobs) is not tuple or len(self.jobs) != self.num_jobs:
            raise ValueError("Invalid job count or container")
        for job in self.jobs:
            if type(job) is not tuple or len(job) != self.num_machines:
                raise ValueError("Invalid operation count or container")
            seen = set()
            for op in job:
                if type(op) is not tuple or len(op) != 2:
                    raise ValueError("Expected a (machine, duration) pair")
                machine, duration = op
                if type(machine) is not int or not 0 <= machine < self.num_machines or machine in seen:
                    raise ValueError("Each job must visit each machine once")
                seen.add(machine)
                if type(duration) is not int or duration < 1:
                    raise ValueError("Expected a positive integer duration")

    def canonical_digest(self) -> str:
        return _digest((self.num_jobs, self.num_machines, self.horizon, self.jobs))

    def full_digest(self) -> str:
        return _digest((self.instance_id, self.num_jobs, self.num_machines, self.horizon, self.jobs))


def compute_horizon(jobs: Jobs, num_jobs: int, num_machines: int) -> tuple[int, int, int]:
    """Return the load bound, greedy reference makespan and frozen midpoint."""
    loads = [0] * num_machines
    for job in jobs:
        for machine, duration in job:
            loads[machine] += duration
    lower = max(max(loads), max(sum(d for _, d in job) for job in jobs))

    next_op = [0] * num_jobs
    job_ready = [0] * num_jobs
    machine_ready = [0] * num_machines
    for _ in range(num_jobs * num_machines):
        candidates = []
        for j, k in enumerate(next_op):
            if k < num_machines:
                machine, duration = jobs[j][k]
                end = max(job_ready[j], machine_ready[machine]) + duration
                candidates.append((end, j, k))
        end, j, k = min(candidates)
        machine = jobs[j][k][0]
        machine_ready[machine] = job_ready[j] = end
        next_op[j] += 1
    reference = max(job_ready)
    return lower, reference, (lower + reference) // 2


def _route(num_machines: int, law: str, stream: _Stream) -> list[int]:
    if law == "UNIFORM_PERM":
        route = list(range(num_machines))
        stream.shuffle(route)
        return route

    # Each stage has five machines in the pilot. Balance smaller fixtures too.
    stages = [[], [], []]
    for machine in range(num_machines):
        stages[3 * machine // num_machines].append(machine)
    for stage in stages:
        stream.shuffle(stage)
    if law == "STAGE_BIDIR" and stream.below(2):
        stages.reverse()
    return [machine for stage in stages for machine in stage]


def _block_records(master_seed, block_index, slots, num_jobs, num_machines):
    if type(num_jobs) is not int or num_jobs < 1 or type(num_machines) is not int or num_machines < 3:
        raise ValueError("The panel requires at least one job and three machines")
    if type(block_index) is not int or not 0 <= block_index < len(_BLOCKS):
        raise ValueError("Unknown block")
    routing, duration, replicate = _BLOCKS[block_index]
    block_id = f"{routing}/{duration}/{replicate}"
    bottlenecks = ()
    if duration == "BOTTLENECK_2X":
        machines = list(range(num_machines))
        _Stream(derive_substream_seed(master_seed, block_id, "block", "bottlenecks")).shuffle(machines)
        bottlenecks = tuple(sorted(machines[:3]))

    for slot in slots:
        route_stream = _Stream(derive_substream_seed(master_seed, block_id, slot, "routing"))
        duration_stream = _Stream(derive_substream_seed(master_seed, block_id, slot, "duration"))
        identifier = derive_substream_seed(master_seed, block_id, slot, "instance_id")
        jobs = tuple(
            tuple(
                (m, (1 + duration_stream.below(99)) * (2 if m in bottlenecks else 1))
                for m in _route(num_machines, routing, route_stream)
            )
            for _ in range(num_jobs)
        )
        lower, reference, horizon = compute_horizon(jobs, num_jobs, num_machines)
        instance = JSSPInstance(f"jssp-{identifier[:16]}", num_jobs, num_machines, horizon, jobs)
        sealed = {
            "block_index": block_index, "block_id": block_id, "slot": slot,
            "routing_law": routing, "duration_law": duration, "replicate": replicate,
            "bottleneck_machines": bottlenecks, "L": lower, "R": reference, "H": horizon,
            "semantic_digest": instance.canonical_digest(),
        }
        yield {"learner_view": instance, "evaluator_sealed": sealed}


def generate_pilot_record(
    *, master_seed: str, block_index: int = 0, slot: int = 0,
    num_jobs: int = 20, num_machines: int = 15,
) -> dict:
    """Construct one isolated slot, for example a single disjoint-seed canary."""
    if type(slot) is not int or slot < 0:
        raise ValueError("Expected a nonnegative slot")
    return next(_block_records(master_seed, block_index, (slot,), num_jobs, num_machines))


class _ExposureRecord(dict):
    """Read-only scalar and tuple fields that serialize directly to a JSON object."""

    __slots__ = ()

    def __init__(self, **fields):
        if self:
            self._reject()
        super().__init__(fields)

    def __deepcopy__(self, memo):
        return self

    def _reject(self, *args, **kwargs):
        raise TypeError("Exposure records are immutable")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _reject


def generate_ceiling_pilot_panel(
    *, master_seed: str = FROZEN_PILOT_MASTER_SEED, num_jobs: int = 20,
    num_machines: int = 15, instances_per_block: int = 8,
) -> dict:
    """Generate the full ordered factorial panel without filtering any horizon."""
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    if type(instances_per_block) is not int or instances_per_block < 1:
        raise ValueError("Expected a positive number of instances per block")
    records = []
    ledger = []
    for index in range(len(_BLOCKS)):
        for record in _block_records(master_seed, index, range(instances_per_block), num_jobs, num_machines):
            records.append(record)
            instance = record["learner_view"]
            ledger.append(_ExposureRecord(
                namespace=NAMESPACE, schema_version=SCHEMA_VERSION, **record["evaluator_sealed"],
                instance_id=instance.instance_id, full_digest=instance.full_digest(),
                eligible_for_future_evidence=False,
            ))
    panel_digest = _digest(ledger)
    return {
        "schema_version": SCHEMA_VERSION, "namespace": NAMESPACE, "master_seed": master_seed,
        "num_jobs": num_jobs, "num_machines": num_machines, "instances_per_block": instances_per_block,
        "records": records, "exposure_ledger": ledger, "panel_digest": panel_digest,
        "setup_cpu_s": time.process_time() - cpu_start,
        "setup_wall_s": time.perf_counter() - wall_start,
    }
