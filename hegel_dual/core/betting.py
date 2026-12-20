"""Exact predictable stakes for fresh blocks and optional finite archives."""

import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from threading import RLock
from types import MappingProxyType
from weakref import WeakMethod

from .schema import EvidenceStatus, StatisticalTestDescriptor, canonical_json, exact


def alpha_spend(j: int, m_j: int = 1) -> Fraction:
    if type(j) is not int or type(m_j) is not int or min(j, m_j) < 1:
        raise ValueError("positive test and family indices required")
    return Fraction(1, 20 * j * (j + 1) * m_j)


@dataclass(frozen=True)
class BettingProcess:
    """The stake for the next block is fixed before observe receives that block."""

    p: Fraction
    stake: Fraction
    j: int = 1
    m_j: int = 1
    archive_size: int | None = None
    archive_only: bool = field(init=False)
    n: int = 0
    total: Fraction = Fraction(0)
    wealth: Fraction = Fraction(1)
    first_crossing_step: int | None = None
    history: tuple[tuple[Fraction, Fraction], ...] = ()
    descriptor: StatisticalTestDescriptor | None = None
    block_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        alpha_spend(self.j, self.m_j)
        object.__setattr__(self, "archive_only", self.archive_size is not None)
        for name in ("p", "stake", "total", "wealth"):
            object.__setattr__(self, name, exact(getattr(self, name)))
        if not 0 < self.p <= 1 or not 0 <= self.stake <= 1 / self.p:
            raise ValueError("null mean or stake outside bounds")
        if (type(self.n) is not int or self.n != len(self.history)
                or (self.first_crossing_step is not None and type(self.first_crossing_step) is not int)):
            raise ValueError("inconsistent observation count or crossing")
        if self.archive_size is not None and (
            type(self.archive_size) is not int or self.archive_size < 1 or self.n > self.archive_size
        ):
            raise ValueError("bad archive size")
        history = tuple((exact(stake), exact(z)) for stake, z in self.history)
        object.__setattr__(self, "history", history)
        object.__setattr__(self, "block_ids", tuple(self.block_ids))
        total, wealth, crossing = Fraction(), Fraction(1), None
        for i, (stake, z) in enumerate(history):
            if not 0 <= stake <= 1 / self.p or not 0 <= z <= 1:
                raise ValueError("invalid observation history")
            wealth *= self._factor(stake, z, self._bound(i, total))
            total += z
            if crossing is None and wealth >= self.threshold:
                crossing = i + 1
        if (total, wealth, crossing) != (self.total, self.wealth, self.first_crossing_step):
            raise ValueError("betting state disagrees with observation history")

    @property
    def threshold(self) -> Fraction:
        return 1 / alpha_spend(self.j, self.m_j)

    @property
    def alarm_triggered(self) -> bool:
        return self.first_crossing_step is not None

    @property
    def status(self) -> EvidenceStatus:
        return EvidenceStatus.S_MINUS_STAT if self.alarm_triggered else EvidenceStatus.UNKNOWN

    @property
    def next_bound(self) -> Fraction:
        return self._bound(self.n, self.total)

    def _bound(self, n, total):
        size = self.archive_size
        if size is None:
            return self.p
        if n == size:
            raise ValueError("archive exhausted")
        return min(Fraction(1), (size * self.p - total) / (size - n))

    def _factor(self, stake, z, bound):
        # Predictably cap the stake if the remaining mean bound has increased.
        if bound > self.p:
            stake = min(stake, 1 / bound)
        return 1 + stake * (z - bound)

    def with_stake(self, stake: Fraction) -> "BettingProcess":
        return replace(self, stake=stake)

    def observe(self, z: Fraction | None, *, block_id: str | None = None) -> "BettingProcess":
        if z is None:
            return self
        z = exact(z)
        if not 0 <= z <= 1:
            raise ValueError("block outside [0, 1]")
        wealth = self.wealth * self._factor(self.stake, z, self.next_bound)
        crossing = self.first_crossing_step
        if crossing is None and wealth >= self.threshold:
            crossing = self.n + 1
        return replace(self, n=self.n + 1, total=self.total + z, wealth=wealth,
                       block_ids=self.block_ids if block_id is None else (*self.block_ids, block_id),
                       first_crossing_step=crossing, history=(*self.history, (self.stake, z)))

    def positive_support(self) -> EvidenceStatus:
        raise ValueError("S_PLUS_STAT is disabled")


@dataclass(frozen=True)
class RegisteredTest:
    """Immutable position of a test in the prospective block ledger."""

    process: BettingProcess
    blocks: tuple[str, ...]


@dataclass(frozen=True)
class AllocationTape:
    """Immutable inputs and the cursors pinned at recovery."""

    token: object
    experiment_id: str
    offers: tuple[BettingProcess, ...] = ()
    unavailable: tuple[tuple[int, str], ...] = ()
    observations: tuple[tuple[int, str, Fraction, BettingProcess], ...] = ()
    origin: object | None = field(default_factory=object)
    recovered_cursors: tuple[tuple[int, int], ...] = ()


@dataclass
class _Experiment:
    head: "TestAllocationRegistry"
    epoch: int = 0
    lock: RLock = field(default_factory=RLock)
    listeners: list = field(default_factory=list)


_experiments: dict[str, _Experiment] = {}
_experiments_lock = RLock()


def _new_stage0_registry(owner):
    """Issue one capability to the process holding the persistent writer lock."""
    from ..stage0.authority import SingleWriterStage0Authority

    if (type(owner) is not SingleWriterStage0Authority or owner._pid != os.getpid()
            or not owner.experiment_id.startswith("stage0:")):
        raise PermissionError("Stage-0 writer required")
    with _experiments_lock:
        if owner.experiment_id in _experiments:
            raise ValueError("Stage-0 experiment already registered")
        registry = TestAllocationRegistry.__new__(TestAllocationRegistry)
        registry._initialize(owner.experiment_id, owner=owner)
        _experiments[owner.experiment_id] = registry._experiment
        return registry


def check_tape_owner(tape: AllocationTape, *, projecting=False) -> None:
    """Only the live writer's current input tape may drive Stage-0 replay."""
    if type(tape) is not AllocationTape or type(tape.experiment_id) is not str:
        raise ValueError("invalid allocation tape")
    if tape.experiment_id.startswith("stage0:"):
        experiment = _experiments.get(tape.experiment_id)
        if experiment is None or tape is not experiment.head.tape:
            raise PermissionError("unissued Stage-0 tape")
        experiment.head._check_access(projecting=projecting)


class TestAllocationRegistry:
    """Observation is irrevocable. Admission advances a separate cursor."""

    __test__ = False

    def __init__(self, experiment_id: str):
        self._initialize(experiment_id)
        with _experiments_lock:
            self._experiment = _experiments.setdefault(experiment_id, self._experiment)
            if self._experiment.head is not self:
                # A duplicate may model a counterfactual, but can never publish or admit it.
                self._epoch = -1
                self._tape = replace(self._tape, origin=None)

    def _initialize(self, experiment_id, *, owner=None):
        if type(experiment_id) is not str or not experiment_id.strip():
            raise ValueError("experiment ID required")
        if experiment_id.startswith("stage0:") != (owner is not None):
            raise PermissionError("Stage-0 requires its live writer, recovery disabled")
        self._owner = None if owner is None else WeakMethod(owner._check_access)
        self._owner_pid = None if owner is None else owner._pid
        self._publishing = False
        self._pending = None
        self._experiment = _Experiment(self)
        self._epoch = 0
        self._tape = AllocationTape(object(), experiment_id)
        self._descriptors: dict[int, StatisticalTestDescriptor] = {}
        self._heads: dict[int, BettingProcess] = {}
        self._consumed: dict[str, tuple[int, Fraction]] = {}
        self._unavailable: dict[str, int] = {}
        self._admitted: dict[int, RegisteredTest] = {}

    def _check_access(self, *, projecting=False):
        # Check the PID before acquiring any possibly inherited thread lock.
        if self._owner is None and not self.experiment_id.startswith("stage0:"):
            return
        check = self._owner and self._owner()
        if (check is None or self._owner_pid != os.getpid() or self.authority is not self
                or self._publishing and not projecting
                or _experiments.get(self.experiment_id) is not self._experiment):
            raise PermissionError("inactive or foreign Stage-0 writer")
        check(self)

    @property
    def lock(self):
        return self._experiment.lock

    @property
    def authority(self):
        return self._experiment.head

    @property
    def recovered_cursors(self):
        return self._tape.recovered_cursors

    @property
    def experiment_id(self):
        return self._tape.experiment_id

    @property
    def tape(self):
        return self._tape

    def subscribe(self, listener):
        """Publish observation inputs independently of evidence submissions."""
        with self.lock:
            if listener not in self._experiment.listeners:
                self._experiment.listeners.append(listener)

    def _advance(self):
        """The first writer at a checkpoint retires every other handle to it."""
        self._experiment.head = self
        self._experiment.epoch += 1
        self._epoch = self._experiment.epoch

    def _publish(self, **changes):
        if self._epoch != self._experiment.epoch:
            self._tape = replace(self._tape, origin=None, **changes)
            return
        self._advance()
        self._tape = replace(self._tape, **changes)
        # Subscribers can project these inputs, never re-enter the writer.
        self._publishing = True
        try:
            for listener in self._experiment.listeners:
                if not listener(self._tape):
                    raise ValueError("inconsistent prospective inputs")
        finally:
            self._publishing = False

    @property
    def descriptors(self):
        return MappingProxyType(self._descriptors)

    @property
    def consumed_blocks(self):
        return MappingProxyType(self._consumed)

    @property
    def unavailable(self):
        return MappingProxyType(self._unavailable)

    @property
    def admitted(self):
        return MappingProxyType(self._admitted)

    @property
    def alpha_spent(self):
        return sum((alpha_spend(j, d.family_size) for j, d in self._descriptors.items()), Fraction())

    def allocate(self, descriptor: StatisticalTestDescriptor, *, archive_size=None) -> BettingProcess:
        self._check_access()
        with self.lock:
            if (type(descriptor) is not StatisticalTestDescriptor
                    or descriptor.experiment_id != self.experiment_id
                    or descriptor.test_index in self._heads or self._consumed
                    or archive_size is not None and archive_size != len(descriptor.block_universe)):
                raise ValueError("expected a fresh prospective allocation")
            j = descriptor.test_index
            process = BettingProcess(descriptor.null_p, descriptor.stake_rule, j,
                                     descriptor.family_size, archive_size, descriptor=descriptor)
            self._descriptors[j] = descriptor
            self._heads[j] = process
            self._publish(offers=(*self._tape.offers, process))
            return process

    def current(self, j: int) -> BettingProcess:
        if type(j) is not int or j not in self._heads:
            raise ValueError("unallocated test")
        return self._heads[j]

    def declare_unavailable(self, j: int, block_id: str) -> None:
        self._check_access()
        with self.lock:
            d = self.current(j).descriptor
            if self._consumed or block_id not in d.block_universe or block_id in self._unavailable:
                raise ValueError("missingness must be declared before observation")
            self._unavailable[block_id] = j
            self._publish(unavailable=(*self._tape.unavailable, (j, block_id)))

    def observe(self, j: int, block_id: str, z: Fraction, *, raw_block_id: str | None = None) -> BettingProcess:
        """Only canonical raw block IDs from the frozen reveal order are accepted."""
        self._check_access()
        with self.lock:
            head = self.current(j)
            order = tuple(k for k in head.descriptor.reveal_order if k not in self._unavailable)
            if (z is None or type(block_id) is not str or block_id in self._consumed
                    or raw_block_id is not None and raw_block_id != block_id
                    or head.n >= len(order) or block_id != order[head.n]):
                raise ValueError("expected the next available, unused block")
            value = exact(z)
            updated = head.observe(value, block_id=block_id)
            self._consumed[block_id] = (j, value)
            self._heads[j] = updated
            self._publish(observations=(
                *self._tape.observations, (j, block_id, value, updated)))
            return updated

    @contextmanager
    def _stage_admission(self):
        """Defer the cursor and epoch change until both engines agree."""
        self._check_access()
        with self.lock:
            if self._pending is not None:
                raise RuntimeError("nested admission")
            self._pending = {}
            try:
                yield self._pending
                if self._pending:
                    self._admitted.update(self._pending)
                    self._advance()
            finally:
                self._pending = None

    def _admit(self, process: BettingProcess) -> RegisteredTest | None:
        """Check issuance and the exact global prefix and advance atomically."""
        self._check_access()
        with self.lock:
            if self._epoch != self._experiment.epoch:
                return None
            j = process.j
            if type(j) is not int or self._heads.get(j) is not process or not process.n:
                return None
            d = self._descriptors[j]
            prior = self._admitted.get(j)
            blocks = tuple(k for k in d.reveal_order if k not in self._unavailable)[:process.n]
            try:
                if replace(process) != process or replace(d) != d:
                    return None
            except (ValueError, TypeError):
                return None
            if (d != process.descriptor or process.archive_size != next(
                    p.archive_size for p in self._tape.offers if p.j == j)
                    or (process.p, process.m_j, process.stake) != (d.null_p, d.family_size, d.stake_rule)
                    or process.block_ids != blocks or len(blocks) != process.n
                    or any(stake != d.stake_rule or self._consumed.get(k) != (j, z)
                           for k, (stake, z) in zip(blocks, process.history, strict=True))):
                return None
            if prior:
                old = prior.process
                if (process.n <= old.n or blocks[:old.n] != prior.blocks
                        or process.history[:old.n] != old.history or process.history[old.n][0] != old.stake
                        or old.alarm_triggered and old.first_crossing_step != process.first_crossing_step):
                    return None
            entry = RegisteredTest(process, blocks)
            if self._pending is None:
                self._admitted[j] = entry
                self._advance()
            else:
                self._pending[j] = entry
            return entry

    def fork(self) -> "TestAllocationRegistry":
        # Sharing the capability also shares its lock and all future admissions.
        return self

    def __copy__(self):
        return self.fork()

    def __deepcopy__(self, memo):
        memo[id(self._tape.token)] = self._tape.token
        return self.fork()

    def checkpoint(self) -> bytes:
        """Persist raw inputs and admission cursors. Pin the latest digest separately."""
        with self.lock:
            return canonical_json(dict(
                experiment_id=self.experiment_id,
                offers=[(p.descriptor, p.archive_size) for p in self._tape.offers],
                unavailable=self._tape.unavailable,
                observations=[row[:3] for row in self._tape.observations],
                admitted=sorted((j, row.process.n) for j, row in self._admitted.items()),
            )).encode()

    @classmethod
    def recover(cls, data: bytes, *, expected_sha256: str) -> "TestAllocationRegistry":
        """Replay a trusted latest checkpoint, including losses not yet submitted."""
        if sha256(data).hexdigest() != expected_sha256:
            raise ValueError("stale or damaged allocation checkpoint")
        rows = json.loads(data)
        ledger = cls.__new__(cls)
        ledger._initialize(rows["experiment_id"])
        with _experiments_lock:
            experiment = _experiments.get(ledger.experiment_id)
            if experiment is None:
                # Publish a cold restart only after fully validating its replay.
                ledger._replay(rows, data)
                _experiments[ledger.experiment_id] = ledger._experiment
                return ledger
        with experiment.lock:
            head = experiment.head
            if head.checkpoint() != data:
                raise ValueError("stale allocation checkpoint")
            ledger._experiment = experiment
            ledger._epoch = experiment.epoch
            # A delayed replay subscriber must also start at the pinned cursors.
            head._tape = replace(head.tape, recovered_cursors=tuple(map(tuple, rows["admitted"])))
            ledger._tape = replace(head.tape, token=object())
            ledger._descriptors = head._descriptors.copy()
            ledger._heads = head._heads.copy()
            ledger._consumed = head._consumed.copy()
            ledger._unavailable = head._unavailable.copy()
            ledger._admitted = head._admitted.copy()
            return ledger

    def _replay(self, rows, data):
        for fields, size in rows["offers"]:
            expected = fields.pop("descriptor_digest")
            d = StatisticalTestDescriptor(**fields)
            if d.descriptor_digest != expected:
                raise ValueError("descriptor mismatch")
            self.allocate(d, archive_size=size)
        for j, block in rows["unavailable"]:
            self.declare_unavailable(j, block)
        admitted = dict(rows["admitted"])
        for j, block, z in rows["observations"]:
            process = self.observe(j, block, z)
            if admitted.get(j) == process.n and self._admit(process) is None:
                raise ValueError("invalid admission cursor")
        if self.checkpoint() != data:
            raise ValueError("inconsistent allocation checkpoint")
        self._tape = replace(self._tape, recovered_cursors=tuple(admitted.items()))
