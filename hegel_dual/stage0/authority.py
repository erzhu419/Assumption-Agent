"""Process ownership and prospective, serialized Stage-0 statistical admission.

All participants must use the same persistent lock directory. A nonempty file
is a permanent tombstone, even when the last writer died before retiring.
"""

from __future__ import annotations

import fcntl
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from weakref import finalize

from ..adapters import PairedExecution
from ..core.betting import TestAllocationRegistry
from ..core.schema import (
    ActionTuple, CoreState, ObservationRecord, StatisticalTestDescriptor, TraceEvent,
    canonical_json, canonical_semantic_hash, exact,
)


class SingleWriterOwnershipError(RuntimeError):
    """No Stage-0 admission is authorized at this entry point."""

    def __init__(self, reason: str, status: str = "PROMOTION_DENIED"):
        self.status = status
        super().__init__(f"{status}: {reason}")


@dataclass(frozen=True)
class CoherentFinitePopulationDesign:
    """Commit missingness and predictor before permuting the available blocks.

    The design has no mutable cursor. Only the owner's observation tape advances
    the prefix used for inference.
    """

    raw_blocks: tuple[str, ...]
    predictor_digest: str
    rng_tape: str
    null_p: Fraction
    unavailable_blocks: tuple[str, ...] = ()
    eligible_blocks: tuple[str, ...] = field(init=False)
    reveal_order: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        p = exact(self.null_p)
        if not 0 < p <= 1:
            raise ValueError("invalid null mean")
        object.__setattr__(self, "null_p", p)
        for name in ("raw_blocks", "unavailable_blocks"):
            blocks = getattr(self, name)
            if (not isinstance(blocks, (tuple, list))
                    or any(type(b) is not str or not b.strip() for b in blocks)
                    or len(set(blocks)) != len(blocks)):
                raise ValueError("expected distinct ordered raw block IDs")
            object.__setattr__(self, name, tuple(blocks))
        if any(type(s) is not str or not s.strip() for s in (self.predictor_digest, self.rng_tape)):
            raise ValueError("predictor and randomization tape commitments required")
        missing = set(self.unavailable_blocks)
        eligible = tuple(b for b in self.raw_blocks if b not in missing)
        if not eligible or len(eligible) + len(missing) != len(self.raw_blocks):
            raise ValueError("empty eligible population or unknown unavailable block")
        object.__setattr__(self, "eligible_blocks", eligible)
        order = list(eligible)
        random.Random(self.rng_tape).shuffle(order)
        object.__setattr__(self, "reveal_order", tuple(order))

    @property
    def N_eligible(self) -> int:
        return len(self.eligible_blocks)

    def next_bound(self, previous_losses=()) -> Fraction:
        losses = tuple(map(exact, previous_losses))
        n = self.N_eligible
        if len(losses) >= n or any(not 0 <= z <= 1 for z in losses):
            raise ValueError("exhausted population or invalid prefix")
        return min(Fraction(1), (n * self.null_p - sum(losses)) / (n - len(losses)))


class SingleWriterStage0Authority:
    """One Core registry and one independently projected Flat ledger per run.

    Episode pairs share both ledgers and the registry lock. Register every
    episode, test, and missing block before submitting the first observation.
    Workers supply a descriptor and a raw block loss, never a process snapshot,
    evidence status, checkpoint, or replacement ledger.
    """

    def __init__(self, experiment_id: str, lock_dir: Path, initial: CoreState | None = None):
        if type(experiment_id) is not str or not experiment_id.strip():
            raise ValueError("experiment ID required")
        directory = Path(lock_dir).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        self._path = directory / f"{sha256(experiment_id.encode()).hexdigest()}.lock"
        self._pid = os.getpid()
        self._identity = dict(experiment_id=experiment_id, owner_pid=self._pid,
                              created_token=uuid4().hex)
        self._fd = os.open(self._path, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        self._close_fd = finalize(self, os.close, self._fd)
        try:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise SingleWriterOwnershipError("experiment already locked") from exc
            if os.fstat(self._fd).st_size:
                raise SingleWriterOwnershipError("retired or lost experiment", "HOLD")
            self._registry = TestAllocationRegistry(experiment_id)
            if self._registry.authority is not self._registry:
                raise SingleWriterOwnershipError("experiment already registered")
            self._append_marker(active=True)
            # Persist the directory entry as well as the marker before any allocation.
            directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            self._episodes: dict[str, PairedExecution] = {}
            self._tests: dict[int, PairedExecution] = {}
            self._designs: dict[int, CoherentFinitePopulationDesign] = {}
            if initial is not None:
                self.register_episode("default", initial)
        except BaseException:
            self._close_fd()
            raise

    @property
    def experiment_id(self) -> str:
        return self._registry.experiment_id

    def _append_marker(self, *, active: bool) -> None:
        line = (canonical_json(dict(self._identity, active=active)) + "\n").encode()
        if os.write(self._fd, line) != len(line):
            raise SingleWriterOwnershipError("incomplete ownership marker", "HOLD")
        os.fsync(self._fd)

    def _check_pid(self):
        # Check before touching a lock possibly inherited from another thread.
        if os.getpid() != self._pid:
            raise SingleWriterOwnershipError("forked handle")

    @contextmanager
    def _locked(self):
        self._check_pid()
        with self._registry.lock:
            if not self._close_fd.alive:
                raise SingleWriterOwnershipError("writer closed", "HOLD")
            if (self._registry.authority is not self._registry
                    or not os.path.samestat(os.fstat(self._fd), self._path.stat(follow_symlinks=False))):
                raise SingleWriterOwnershipError("ownership lost", "HOLD")
            yield

    @classmethod
    def recover(cls, *args, **kwargs):
        raise SingleWriterOwnershipError("Stage-0 recovery disabled")

    def __enter__(self):
        with self._locked():
            return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._check_pid()
        with self._registry.lock:
            if self._close_fd.alive:
                try:
                    self._append_marker(active=False)
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
                finally:
                    self._close_fd()

    @property
    def core_writes(self) -> int:
        with self._locked():
            return sum(len(pair.state.evidence) for pair in self._episodes.values())

    @property
    def flat_writes(self) -> int:
        with self._locked():
            return sum(len(pair.flat.evidence_tbl) for pair in self._episodes.values())

    def register_episode(self, episode_id: str, initial: CoreState) -> None:
        with self._locked():
            if (type(episode_id) is not str or not episode_id.strip()
                    or episode_id in self._episodes or self._registry.consumed_blocks
                    or type(initial) is not CoreState or initial != initial.new_episode()
                    or initial.allocation is not None or initial.allocation_token is not None
                    or initial.experiment_id not in (None, self.experiment_id)):
                raise ValueError("expected a fresh, unbound prospective episode")
            self._episodes[episode_id] = PairedExecution(replace(initial, allocation=self._registry))

    def allocate(self, descriptor: StatisticalTestDescriptor, *, episode_id: str = "default",
                 design: CoherentFinitePopulationDesign | None = None) -> None:
        with self._locked():
            if type(descriptor) is not StatisticalTestDescriptor or episode_id not in self._episodes:
                raise ValueError("registered episode and descriptor required")
            d = replace(descriptor)  # Revalidate the complete contract and digest.
            pair = self._episodes[episode_id]
            claim = pair.flat.claims_tbl.get(d.claim_id)
            context = claim and pair.flat.contexts_tbl.get(claim.context_id)
            if (d != descriptor or not context or (claim.claim_version, claim.param_scope, context.digest)
                    != (d.claim_version, d.param_scope, d.context_digest)):
                raise ValueError("invalid active claim, scope, context or descriptor")
            if any(set(d.block_universe).intersection(plan.unavailable_blocks)
                   for plan in self._designs.values()):
                raise ValueError("unavailable block reused")
            size = None
            if design is not None:
                if (type(design) is not CoherentFinitePopulationDesign or design != replace(design)
                        or (d.block_universe, d.reveal_order, d.null_p)
                        != (design.eligible_blocks, design.reveal_order, design.null_p)
                        or set(d.block_universe).intersection(self._registry.unavailable)
                        or any(set(design.unavailable_blocks).intersection(old.block_universe)
                               for old in self._registry.descriptors.values())):
                    raise ValueError("descriptor must bind the coherent eligible population")
                size = design.N_eligible
            self._registry.allocate(d, archive_size=size)
            self._tests[d.test_index] = pair
            if design is not None:
                self._designs[d.test_index] = design

    def declare_unavailable(self, j: int, block_id: str) -> None:
        with self._locked():
            if any(block_id in plan.eligible_blocks for plan in self._designs.values()):
                raise ValueError("finite population already frozen before randomization")
            self._registry.declare_unavailable(j, block_id)

    def submit_statistical_observation(
        self, descriptor: StatisticalTestDescriptor, block_id: str, z: Fraction, *,
        predictor_digest: str | None = None, raw_block_id: str | None = None,
        claim_id: str | None = None,
    ) -> TraceEvent:
        """Admit the next paid block under the same lock as both transitions."""
        with self._locked():
            registry = self._registry
            if type(descriptor) is not StatisticalTestDescriptor:
                raise ValueError("statistical descriptor required")
            j = descriptor.test_index
            pair = self._tests.get(j)
            claim = descriptor.claim_id if claim_id is None else claim_id
            action = ActionTuple("REQUEST_PROBE", claim, probe_slot=block_id)
            spent = pair.state.budget.spent if pair else 0
            denied = TraceEvent(action, "", None, "PROMOTION_DENIED", 0, spent)
            if (not pair or pair.state.terminal or descriptor != registry.descriptors[j]
                    or claim != descriptor.claim_id or type(block_id) is not str
                    or raw_block_id is not None and raw_block_id != block_id
                    or block_id in registry.consumed_blocks or type(z) not in (Fraction, int, float)):
                return denied
            head = registry.current(j)
            order = tuple(b for b in descriptor.reveal_order if b not in registry.unavailable)
            if head.n >= len(order) or order[head.n] != block_id:
                return denied
            design = self._designs.get(j)
            if design is not None:
                if predictor_digest != design.predictor_digest:
                    return denied
                if head.next_bound != design.next_bound(loss for _, loss in head.history):
                    raise SingleWriterOwnershipError("inconsistent population bound", "HOLD")
            value = exact(z)
            if not 0 <= value <= 1:
                return denied
            token = canonical_semantic_hash((descriptor.descriptor_digest, design, block_id))
            if pair.state.budget.remaining < 2:
                # Let both engines record exhaustion without revealing or consuming a block.
                return pair.commit(action, ObservationRecord(), token)
            try:
                bet = registry.observe(j, block_id, value, raw_block_id=raw_block_id)
                event = pair.commit(action, ObservationRecord(probe_slot=block_id, bet=bet),
                                    token, registry=registry)
                if event.verdict != bet.status:
                    raise SingleWriterOwnershipError("observation failed admission", "HOLD")
                return event
            except BaseException:
                # An unexpected replay failure after an irrevocable reveal kills the run.
                self.close()
                raise
