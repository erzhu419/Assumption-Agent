"""Process ownership and prospective, serialized Stage-0 statistical admission.

One trusted directory records every claimed ID, including crashed runs.
Only isolated tests may opt into a separate directory.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import random
import re
import stat
import sys
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import Lock, get_ident
from types import MappingProxyType
from uuid import uuid4
from weakref import finalize

from ..adapters import PairedExecution
from ..core.betting import _new_stage0_registry
from ..core.schema import (
    ActionTuple, CoreState, ObservationRecord, StatisticalTestDescriptor, TraceEvent,
    canonical_json, canonical_semantic_hash, exact,
)
from . import CostPlan, _Loss, _exact_loss


DEFAULT_STAGE0_LOCK_ROOT = Path(__file__).resolve().parents[2] / "workflow/stage0_k0/locks"
_CLAIMED_EXPERIMENT_IDS: set[str] = set()
_CLAIM_LOCK = Lock()
INDEPENDENT_ENTROPY_COMMITTED = "INDEPENDENT_ENTROPY_COMMITTED"
DETERMINISTIC_DESCRIPTIVE = "DETERMINISTIC_DESCRIPTIVE"
V2_ESTIMAND_SCOPE = "split_prefix_confirmation_cohort_not_client_specific"
_GENERIC_PURPOSE = "generic_finite_population"
_V2_PURPOSES = ("k0_v2_paid", "k0_v2_finite")
_INVALID_RANDOMIZATION = (
    "inferential finite-population design requires authenticated randomization commitment and derived tape"
)


def derive_committed_rng_tape(eligible_blocks, predictor_digest, commitment_digest,
                              randomization_entropy_hex, *, tape_context=()) -> str:
    """Bind a purpose-specific permutation to the exact ordered eligible population."""
    if (any(type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value)
            for value in (commitment_digest, randomization_entropy_hex))
            or type(tape_context) not in (tuple, list)):
        raise ValueError(_INVALID_RANDOMIZATION)
    context = tuple(tape_context)
    # Generic designs may explicitly omit a protocol version.
    parts = context[1:] if len(context) == 4 and context[:2] == (None, _GENERIC_PURPOSE) else context
    if any(type(item) not in (str, int) for item in parts):
        raise ValueError(_INVALID_RANDOMIZATION)
    return canonical_semantic_hash((
        "coherent_finite_rng_tape", tuple(eligible_blocks), predictor_digest,
        commitment_digest, randomization_entropy_hex, context,
    ))


def canonical_reveal_order(eligible_blocks, rng_tape) -> tuple[str, ...]:
    """Permute this exact ordered population with its dedicated committed tape."""
    order = list(eligible_blocks)
    random.Random(rng_tape).shuffle(order)
    return tuple(order)


def _close_record(fd):
    try:
        os.close(fd)
    except OSError as exc:
        # A lost descriptor may itself have triggered retirement.
        if exc.errno != errno.EBADF:
            raise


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
    committed_losses: Mapping[str, _Loss] | tuple[tuple[str, Fraction], ...] = field(kw_only=True)
    randomization_mode: str = DETERMINISTIC_DESCRIPTIVE
    randomization_entropy_hex: str | None = None
    commitment_digest: str | None = None
    tape_context: tuple[str | int | None, ...] = ()
    test_index: int | None = None
    variant_id: str | None = None
    schedule_purpose: str | None = None
    protocol_version: str | None = None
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
        if type(self.predictor_digest) is not str or not self.predictor_digest.strip():
            raise ValueError("predictor commitment required")
        if (type(self.randomization_mode) is not str or self.randomization_mode not in
                (INDEPENDENT_ENTROPY_COMMITTED, DETERMINISTIC_DESCRIPTIVE)):
            raise ValueError("invalid finite-population randomization mode")
        missing = set(self.unavailable_blocks)
        eligible = tuple(b for b in self.raw_blocks if b not in missing)
        if not eligible or len(eligible) + len(missing) != len(self.raw_blocks):
            raise ValueError("empty eligible population or unknown unavailable block")
        object.__setattr__(self, "eligible_blocks", eligible)
        if self.randomization_mode == INDEPENDENT_ENTROPY_COMMITTED:
            context = (self.protocol_version, self.schedule_purpose, self.test_index, self.variant_id)
            if (type(self.test_index) is not int or self.test_index < 1
                    or type(self.variant_id) is not str or not self.variant_id.strip()
                    or type(self.schedule_purpose) is not str
                    or self.schedule_purpose not in (*_V2_PURPOSES, _GENERIC_PURPOSE)
                    or type(self.tape_context) not in (tuple, list)
                    or tuple(self.tape_context) != context
                    or tuple(map(type, self.tape_context)) != tuple(map(type, context))):
                raise ValueError(_INVALID_RANDOMIZATION)
            if self.schedule_purpose == _GENERIC_PURPOSE:
                if (self.protocol_version not in (None, "generic")
                        or self.commitment_digest != canonical_semantic_hash((
                            "generic_finite_commitment", self.test_index, self.variant_id,
                            eligible, self.predictor_digest))):
                    raise ValueError(_INVALID_RANDOMIZATION)
            elif self.protocol_version != "v2.0":
                raise ValueError(_INVALID_RANDOMIZATION)
            expected = derive_committed_rng_tape(
                eligible, self.predictor_digest, self.commitment_digest,
                self.randomization_entropy_hex, tape_context=context)
            if type(self.rng_tape) is not str or self.rng_tape != expected:
                raise ValueError(_INVALID_RANDOMIZATION)
        elif type(self.rng_tape) is not str or not self.rng_tape.strip():
            raise ValueError("randomization tape required")
        object.__setattr__(self, "tape_context", tuple(self.tape_context))
        losses = self.committed_losses
        # dataclasses.replace revalidates the immutable table when allocating.
        if not isinstance(losses, Mapping) and type(losses) is not tuple:
            raise ValueError("committed losses required")
        rows = tuple(losses.items()) if isinstance(losses, Mapping) else losses
        table = {key: _exact_loss(loss) for key, loss in rows}
        if (len(rows) != len(table) or set(table) != set(eligible)
                or any(type(key) is not str or not 0 <= loss <= 1 for key, loss in table.items())):
            raise ValueError("commit one bounded loss per eligible block")
        object.__setattr__(self, "committed_losses", tuple(sorted(table.items())))
        object.__setattr__(self, "reveal_order", canonical_reveal_order(eligible, self.rng_tape))

    @property
    def N_eligible(self) -> int:
        return len(self.eligible_blocks)

    def next_bound(self, previous_losses=()) -> Fraction:
        losses = tuple(map(_exact_loss, previous_losses))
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
        test_id = os.environ.get("PYTEST_CURRENT_TEST", "").strip()
        if directory != DEFAULT_STAGE0_LOCK_ROOT and not (
                allow_test_lock_dir is True and "pytest" in sys.modules and "::" in test_id):
            raise ValueError("custom lock roots are for isolated tests only")
        self._cost_plan = replace(cost_plan)
        self._plan_digest = canonical_semantic_hash(self._cost_plan)
        self._pid = os.getpid()
        self._active_thread = None
        self._identity = dict(experiment_id=experiment_id, owner_pid=self._pid, created_token=uuid4().hex)
        self._lock_root = directory
        self._path = directory / f"{sha256(experiment_id.encode()).hexdigest()}.lock"
        self._tomb_path = directory / "_tombstones.jsonl"
        self._tomb_min_size = 0
        self._anchor = directory / "_tombstones.inode"
        self._episodes: dict[str, PairedExecution] = {}
        self._tests: dict[int, PairedExecution] = {}
        self._designs: dict[int, CoherentFinitePopulationDesign] = {}
        self._registered_schedules: Mapping[int, bytes] = MappingProxyType({})
        self._registered_audit_snapshot: bytes | None = None
        self._registered_audit_sha256: str | None = None
        self._v2_parser_rows: frozenset[tuple[str, int]] = frozenset()
        self._v2_client_splits: Mapping[tuple[str, str], str] = MappingProxyType({})
        self._v2_bundle_ids: frozenset[str] = frozenset()
        self._v2_eligible_digests: set[str] = set()
        self._v2_entropy: str | None = None
        self._v2_arena_a_roster_sha256: str | None = None
        self._descriptor_digests: dict[int, str] = {}
        self._descriptor_snapshots: dict[int, str] = {}
        self._design_snapshots: dict[int, tuple[str, str]] = {}
        handles = ExitStack()
        self._close_fd = finalize(self, handles.close)
        try:
            self._claim(handles)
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

    def _claim(self, handles):
        self._lock_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        root = self._dir_fd = os.open(self._lock_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        handles.callback(_close_record, root)
        append = os.O_RDWR | os.O_APPEND

        def open_record(path, flags):
            fd = os.open(path.name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=root)
            handles.callback(_close_record, fd)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SingleWriterOwnershipError("invalid ownership record", "HOLD")
            return fd

        # A second hard link pins the journal inode across fresh interpreters
        # even if the journal pathname alone is rotated.
        fcntl.flock(root, fcntl.LOCK_EX)
        try:
            if os.path.lexists(self._anchor):
                self._journal_fd = open_record(self._tomb_path, append)
            else:
                self._journal_fd = open_record(self._tomb_path, append | os.O_CREAT | os.O_EXCL)
                os.link(self._tomb_path.name, self._anchor.name, src_dir_fd=root, dst_dir_fd=root,
                        follow_symlinks=False)
                os.fsync(root)
            self._tomb_fd = open_record(self._tomb_path, os.O_RDONLY)
        finally:
            fcntl.flock(root, fcntl.LOCK_UN)

        with self._journal_lock():
            prior = self._entry()
            if prior and not os.path.lexists(self._path):
                raise SingleWriterOwnershipError("lock missing", "HOLD")
            self._fd = open_record(self._path, append | os.O_CREAT)
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise SingleWriterOwnershipError("experiment already locked") from exc
            if prior or os.fstat(self._fd).st_size:
                raise SingleWriterOwnershipError("retired or lost experiment", "HOLD")
            # Independent roots have independent file locks. Reserve the ID once
            # per process, even if every persistent ownership record disappears.
            with _CLAIM_LOCK:
                if self.experiment_id in _CLAIMED_EXPERIMENT_IDS:
                    raise SingleWriterOwnershipError("experiment already claimed", "HOLD")
                _CLAIMED_EXPERIMENT_IDS.add(self.experiment_id)
            self._append_marker(active=True)
            self._tomb_min_size = os.fstat(self._tomb_fd).st_size
            os.fsync(root)

    @contextmanager
    def _journal_lock(self):
        fcntl.flock(self._journal_fd, fcntl.LOCK_EX)
        try:
            if not os.path.samestat(os.fstat(self._dir_fd), os.lstat(self._lock_root)):
                raise SingleWriterOwnershipError("lock root replaced", "HOLD")
            info = os.fstat(self._tomb_fd)
            if (not os.path.samestat(info, os.fstat(self._journal_fd))
                    or not os.path.samestat(info, os.lstat(self._tomb_path))
                    or not os.path.samestat(info, os.lstat(self._anchor))):
                raise SingleWriterOwnershipError("journal replaced", "HOLD")
            if info.st_size < self._tomb_min_size:
                raise SingleWriterOwnershipError("journal truncated", "HOLD")
            yield
        finally:
            fcntl.flock(self._journal_fd, fcntl.LOCK_UN)

    def _entry(self):
        data = os.pread(self._tomb_fd, os.fstat(self._tomb_fd).st_size, 0)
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
            audit = self._registered_audit_snapshot
            if (bool(self._registered_schedules) != (audit is not None)
                    or audit is not None and sha256(audit).hexdigest() != self._registered_audit_sha256):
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

    def _record_v2_ownership(self, ownership):
        self._v2_parser_rows = ownership.parser_rows
        self._v2_client_splits = ownership.client_splits
        self._v2_bundle_ids = ownership.bundle_ids
        self._v2_eligible_digests = set(ownership.eligible_digests)
        self._v2_entropy = ownership.entropy
        self._v2_arena_a_roster_sha256 = ownership.arena_a_roster_sha256

    def register_v2_schedules(self, power_audit: Mapping) -> None:
        """Pin the complete paid and hypothetical audit before any allocations."""
        from .k0_v2_manifest import _validate_v2_power_audit

        with self._locked():
            if self._registered_schedules or self._tests:
                raise ValueError("v2 schedules must be registered once before allocation")
            snapshot, schedules, ownership = _validate_v2_power_audit(power_audit, self._cost_plan)
            self._registered_audit_sha256 = sha256(snapshot).hexdigest()
            self._registered_audit_snapshot = snapshot
            self._registered_schedules = schedules
            self._record_v2_ownership(ownership)

    def _verify_v2_schedule(self, d, design, schedule):
        from .k0_v2_manifest import _validate_v2_case, _validate_v2_ownership

        snapshot = self._registered_schedules.get(d.test_index)
        if schedule is not None:
            supplied = _validate_v2_case(schedule, self._cost_plan)
            if self._registered_schedules and snapshot != supplied:
                raise ValueError("supplied schedule differs from registered audit")
            snapshot = supplied
        if snapshot is None:
            raise ValueError("authenticated v2 allocation schedule required")
        case = json.loads(snapshot)
        finite = design.schedule_purpose == "k0_v2_finite"
        record = case["finite_population"] if finite else case
        population = record["eligible_blocks"] if finite else case["block_ids"]
        fields = ("protocol_version", "schedule_purpose", "test_index", "variant_id",
                  "predictor_digest", "randomization_mode", "randomization_entropy_hex",
                  "commitment_digest", "rng_tape")
        if (any(getattr(design, name) != record[name] for name in fields)
                or (d.test_index, d.variant_id, d.family_size, d.estimand, d.null_p, d.stake_rule)
                != (case["j"], case["bundle_id"], case["m_j"], case["estimand_scope"],
                    Fraction(case["p_j"]), Fraction(case["stake"]))
                or (d.bound, d.units) != (1, "fraction")
                or design.raw_blocks != tuple(population) or design.unavailable_blocks
                or design.tape_context != tuple(record["tape_context"])
                or design.reveal_order != tuple(record["reveal_order"])
                or finite and {k: str(v) for k, v in design.committed_losses} != record["committed_losses"]):
            raise ValueError("descriptor and design must bind the authenticated v2 schedule")
        # Registration already reserved every parent case, including the five
        # blocks outside each hypothetical finite population.
        if self._registered_schedules:
            return None
        return _validate_v2_ownership(
            (case,), parser_rows=self._v2_parser_rows, client_splits=self._v2_client_splits,
            bundle_ids=self._v2_bundle_ids, eligible_digests=self._v2_eligible_digests,
            entropy=self._v2_entropy,
            arena_a_roster_sha256=self._v2_arena_a_roster_sha256)

    def allocate(self, descriptor: StatisticalTestDescriptor, *, episode_id: str = "default",
                 design: CoherentFinitePopulationDesign | None = None,
                 schedule: Mapping | None = None) -> None:
        """For v2 pass the entire matching power-audit case or register the audit first."""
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
            ownership = None
            # A descriptor for the v2 cohort cannot silently fall back to
            # unbounded or generic inference when provenance is omitted.
            v2_required = (d.estimand == V2_ESTIMAND_SCOPE or schedule is not None
                           or bool(self._registered_schedules))
            if design is None and v2_required:
                raise ValueError("v2 schedule requires an inferential design")
            if design is not None:
                if type(design) is not CoherentFinitePopulationDesign:
                    raise ValueError("expected a coherent finite-population design")
                if design.randomization_mode != INDEPENDENT_ENTROPY_COMMITTED:
                    raise ValueError("finite-population inference requires independent committed entropy")
                # Recheck the context, generic commitment and tape even when
                # the caller modified a frozen design after construction.
                validated = replace(design)
                if (validated.test_index, validated.variant_id) != (d.test_index, d.variant_id):
                    raise ValueError("schedule allocation index or variant does not match the descriptor")
                if (design != validated
                        or (d.block_universe, d.reveal_order, d.null_p)
                        != (design.eligible_blocks, design.reveal_order, design.null_p)
                        or set(d.block_universe).intersection(self._registry.unavailable)
                        or any(set(design.unavailable_blocks).intersection(old.block_universe)
                               for old in self._registry.descriptors.values())):
                    raise ValueError("descriptor must bind the coherent eligible population")
                design = validated
                if design.schedule_purpose in _V2_PURPOSES:
                    ownership = self._verify_v2_schedule(d, design, schedule)
                elif v2_required:
                    raise ValueError("generic design cannot authorize a v2 schedule")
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
                if ownership is not None:
                    self._record_v2_ownership(ownership)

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
        self, descriptor: StatisticalTestDescriptor, block_id: str, z: _Loss, *,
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
                    or block_id in registry.consumed_blocks):
                return denied
            descriptor = registry.descriptors[j]
            head = registry.current(j)
            order = tuple(b for b in descriptor.reveal_order if b not in registry.unavailable)
            if head.n >= len(order) or order[head.n] != block_id:
                return denied
            try:
                value = _exact_loss(z)
            except (TypeError, ValueError):
                return denied
            if not 0 <= value <= 1:
                return denied
            design = self._designs.get(j)
            if design is not None:
                if (predictor_digest != design.predictor_digest
                        or value != dict(design.committed_losses)[block_id]):
                    return denied
                if head.next_bound != design.next_bound(loss for _, loss in head.history):
                    raise SingleWriterOwnershipError("inconsistent population bound", "HOLD")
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
