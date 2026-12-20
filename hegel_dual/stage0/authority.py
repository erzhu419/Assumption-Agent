"""Process ownership and prospective, serialized Stage-0 statistical admission.

One trusted directory records every claimed ID, including crashed runs.
Only isolated tests may opt into a separate directory.
"""

from __future__ import annotations

import fcntl
import json
import os
import random
import stat
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import get_ident
from uuid import uuid4
from weakref import finalize

from ..adapters import PairedExecution
from ..core.betting import _new_stage0_registry
from ..core.schema import (
    ActionTuple, CoreState, ObservationRecord, StatisticalTestDescriptor, TraceEvent,
    canonical_json, canonical_semantic_hash, exact,
)
from . import CostPlan


DEFAULT_STAGE0_LOCK_ROOT = Path(__file__).resolve().parents[2] / "workflow/stage0_k0/locks"


def _committed_loss(value) -> Fraction:
    # A fixed loss table must distinguish even values beyond M0's float precision.
    return Fraction(str(value)) if type(value) is float else exact(value)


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
    committed_losses: Mapping[str, Fraction] | tuple[tuple[str, Fraction], ...] | None = None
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
        losses = self.committed_losses
        if losses is not None:
            rows = tuple(losses.items() if isinstance(losses, Mapping) else losses)
            table = {key: _committed_loss(loss) for key, loss in rows}
            if (len(rows) != len(table) or set(table) != set(eligible)
                    or any(not 0 <= loss <= 1 for loss in table.values())):
                raise ValueError("commit one bounded loss per eligible block")
            object.__setattr__(self, "committed_losses", tuple((key, table[key]) for key in eligible))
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

    def __init__(self, experiment_id: str, initial: CoreState | None = None, *,
                 cost_plan: CostPlan = CostPlan(), lock_dir: Path | None = None,
                 allow_test_lock_dir: bool = False):
        if (type(experiment_id) is not str or not experiment_id.startswith("stage0:")
                or not experiment_id.removeprefix("stage0:").strip()):
            raise ValueError("a stage0: experiment ID is required")
        if type(cost_plan) is not CostPlan:
            raise ValueError("expected a frozen cost plan")
        if initial is not None and type(initial) is not CoreState:
            raise ValueError("expected an initial CoreState")
        directory = DEFAULT_STAGE0_LOCK_ROOT if lock_dir is None else Path(lock_dir).absolute()
        if directory != DEFAULT_STAGE0_LOCK_ROOT and allow_test_lock_dir is not True:
            raise ValueError("custom lock roots are for isolated tests only")
        self._cost_plan = replace(cost_plan)
        self._plan_digest = canonical_semantic_hash(self._cost_plan)
        self._pid = os.getpid()
        self._active_thread = None
        self._identity = dict(experiment_id=experiment_id, owner_pid=self._pid, created_token=uuid4().hex)
        self._path = directory / f"{sha256(experiment_id.encode()).hexdigest()}.lock"
        self._journal = directory / "_tombstones.jsonl"
        self._anchor = directory / "_tombstones.inode"
        self._episodes: dict[str, PairedExecution] = {}
        self._tests: dict[int, PairedExecution] = {}
        self._designs: dict[int, CoherentFinitePopulationDesign] = {}
        self._descriptor_digests: dict[int, str] = {}
        self._descriptor_snapshots: dict[int, str] = {}
        self._design_snapshots: dict[int, tuple[str, str]] = {}
        handles = ExitStack()
        self._close_fd = finalize(self, handles.close)
        try:
            self._claim(directory, handles)
            self._registry = _new_stage0_registry(self)
        except (OSError, ValueError) as exc:
            self._close_fd()
            raise SingleWriterOwnershipError("cannot establish exclusive ownership", "HOLD") from exc
        except BaseException:
            self._close_fd()
            raise
        if initial is not None:
            try:
                self.register_episode("default", initial)
            except BaseException:
                self.close()
                raise

    @property
    def experiment_id(self) -> str:
        return self._identity["experiment_id"]

    @property
    def cost_plan(self) -> CostPlan:
        return replace(self._cost_plan)

    def _claim(self, directory, handles):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        root = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        handles.callback(os.close, root)
        flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK

        def open_record(path, extra_flags=0):
            fd = os.open(path.name, flags | extra_flags, 0o600, dir_fd=root)
            handles.callback(os.close, fd)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SingleWriterOwnershipError("invalid ownership record", "HOLD")
            return fd

        # A second hard link pins the journal inode across fresh interpreters
        # even if the journal pathname alone is rotated.
        fcntl.flock(root, fcntl.LOCK_EX)
        try:
            if os.path.lexists(self._anchor):
                self._journal_fd = open_record(self._journal)
            else:
                self._journal_fd = open_record(self._journal, os.O_CREAT | os.O_EXCL)
                os.link(self._journal.name, self._anchor.name, src_dir_fd=root, dst_dir_fd=root,
                        follow_symlinks=False)
                os.fsync(root)
        finally:
            fcntl.flock(root, fcntl.LOCK_UN)

        with self._journal_lock():
            prior = self._entry()
            if prior and not os.path.lexists(self._path):
                raise SingleWriterOwnershipError("lock missing", "HOLD")
            self._fd = open_record(self._path, os.O_CREAT)
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise SingleWriterOwnershipError("experiment already locked") from exc
            if prior or os.fstat(self._fd).st_size:
                raise SingleWriterOwnershipError("retired or lost experiment", "HOLD")
            self._append_marker(active=True)
            os.fsync(root)

    @contextmanager
    def _journal_lock(self):
        fcntl.flock(self._journal_fd, fcntl.LOCK_EX)
        try:
            info = os.fstat(self._journal_fd)
            if not all(os.path.samestat(info, os.lstat(p)) for p in (self._journal, self._anchor)):
                raise SingleWriterOwnershipError("journal replaced", "HOLD")
            yield
        finally:
            fcntl.flock(self._journal_fd, fcntl.LOCK_UN)

    def _entry(self):
        data = os.pread(self._journal_fd, os.fstat(self._journal_fd).st_size, 0)
        if data and not data.endswith(b"\n"):
            raise SingleWriterOwnershipError("incomplete journal", "HOLD")
        entry = None
        for line in data.splitlines():
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("experiment_id"), str):
                raise SingleWriterOwnershipError("invalid journal", "HOLD")
            if row["experiment_id"] == self.experiment_id:
                entry = row
        return entry

    def _append_marker(self, *, active: bool) -> None:
        line = (canonical_json(dict(self._identity, active=active)) + "\n").encode()
        for fd in (self._journal_fd, self._fd):
            if os.write(fd, line) != len(line):
                raise SingleWriterOwnershipError("incomplete ownership marker", "HOLD")
            os.fsync(fd)

    def _check_pid(self):
        if os.getpid() != self._pid:
            raise SingleWriterOwnershipError("forked handle")

    def _check_access(self, registry):
        # Even a live registry cannot be driven directly by another worker.
        if (os.getpid() != self._pid or not self._close_fd.alive
                or registry is not self._registry or get_ident() != self._active_thread):
            raise PermissionError("the active Stage-0 coordinator is required")

    def _verify_ownership(self):
        try:
            with self._journal_lock():
                if not os.path.samestat(os.fstat(self._fd), os.lstat(self._path)):
                    raise SingleWriterOwnershipError("lock replaced", "HOLD")
                active = dict(self._identity, active=True)
                marker = os.pread(self._fd, os.fstat(self._fd).st_size, 0)
                if (self._registry.authority is not self._registry or self._entry() != active
                        or marker != (canonical_json(active) + "\n").encode()):
                    raise SingleWriterOwnershipError("ownership lost", "HOLD")
        except FileNotFoundError as exc:
            raise SingleWriterOwnershipError("lock missing", "HOLD") from exc
        except (OSError, ValueError) as exc:
            raise SingleWriterOwnershipError("invalid ownership record", "HOLD") from exc

    @contextmanager
    def _locked(self):
        self._check_pid()
        with self._registry.lock:
            if not self._close_fd.alive:
                raise SingleWriterOwnershipError("writer closed", "HOLD")
            if self._active_thread is not None:
                raise SingleWriterOwnershipError("reentrant writer")
            try:
                self._verify_ownership()
                self._verify_commitments()
                yield
            except SingleWriterOwnershipError as exc:
                if exc.status == "HOLD":
                    self._close_fd()
                raise

    @contextmanager
    def _transition(self):
        """After mutation begins, an unexpected error permanently retires the run."""
        self._active_thread = get_ident()
        try:
            yield
        except BaseException as exc:
            self._close_fd()
            raise SingleWriterOwnershipError("failed paired transition", "HOLD") from exc
        finally:
            self._active_thread = None

    def _verify_commitments(self):
        try:
            if (self._plan_digest != canonical_semantic_hash(self._cost_plan)
                    or self._registry.descriptors.keys() != self._tests.keys()):
                raise ValueError
            for j, d in self._registry.descriptors.items():
                snapshot = canonical_json(d)
                if (self._descriptor_snapshots[j] != snapshot
                        or self._descriptor_digests[j] != sha256(snapshot.encode()).hexdigest()
                        or self._registry.current(j).descriptor != d):
                    raise ValueError
                design = canonical_json(self._designs.get(j))
                if self._design_snapshots[j] != (design, sha256(design.encode()).hexdigest()):
                    raise ValueError
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise SingleWriterOwnershipError("tampered contract commitment", "HOLD") from exc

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
                    self._verify_ownership()
                    with self._journal_lock():
                        self._append_marker(active=False)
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
            with self._transition():
                self._episodes[episode_id] = PairedExecution(
                    replace(initial, allocation=self._registry), cost_plan=self._cost_plan)

    def allocate(self, descriptor: StatisticalTestDescriptor, *, episode_id: str = "default",
                 design: CoherentFinitePopulationDesign | None = None) -> None:
        with self._locked():
            if type(descriptor) is not StatisticalTestDescriptor or episode_id not in self._episodes:
                raise ValueError("registered episode and descriptor required")
            d = replace(descriptor)  # Revalidate the complete contract and digest.
            pair = self._episodes[episode_id]
            claim = pair.flat.claims_tbl.get(d.claim_id)
            context = claim and pair.flat.contexts_tbl.get(claim.context_id)
            if (d != descriptor or d.experiment_id != self.experiment_id
                    or d.test_index in self._tests or self._registry.consumed_blocks
                    or not context or (claim.claim_version, claim.param_scope, context.digest)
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
                design = replace(design)
                size = design.N_eligible
            j = d.test_index
            snapshot, finite = canonical_json(d), canonical_json(design)
            with self._transition():
                self._registry.allocate(d, archive_size=size)
                self._tests[j] = pair
                self._descriptor_snapshots[j] = snapshot
                self._descriptor_digests[j] = sha256(snapshot.encode()).hexdigest()
                self._design_snapshots[j] = (finite, sha256(finite.encode()).hexdigest())
                if design is not None:
                    self._designs[j] = design
                self._verify_commitments()

    def declare_unavailable(self, j: int, block_id: str) -> None:
        with self._locked():
            if any(block_id in plan.eligible_blocks for plan in self._designs.values()):
                raise ValueError("finite population already frozen before randomization")
            if (self._registry.consumed_blocks or block_id in self._registry.unavailable
                    or block_id not in self._registry.current(j).descriptor.block_universe):
                raise ValueError("expected an available prospective block")
            with self._transition():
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
            descriptor = registry.descriptors[j]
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
            losses = design.committed_losses if design is not None else None
            try:
                value = exact(z) if losses is None else _committed_loss(z)
            except ValueError:
                return denied
            if not 0 <= value <= 1 or losses is not None and dict(losses)[block_id] != value:
                return denied
            token = canonical_semantic_hash((descriptor.descriptor_digest, design, block_id))
            with self._transition():
                if pair.state.budget.remaining < self._cost_plan.probe_cost:
                    event = pair.commit(action, ObservationRecord(), token)
                    return replace(event, action=replace(event.action))
                bet = registry.observe(j, block_id, value, raw_block_id=raw_block_id)
                # Input listeners run inside observe. Recheck their effects before admission.
                self._verify_ownership()
                self._verify_commitments()
                event = pair.commit(action, ObservationRecord(probe_slot=block_id, bet=bet),
                                    token, registry=registry)
                detached = replace(bet, descriptor=replace(bet.descriptor))
                return replace(event, action=replace(event.action),
                               observation=replace(event.observation, bet=detached))
