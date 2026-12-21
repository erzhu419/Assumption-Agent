"""K0-1 gates on local, synthetic inputs only."""

import dis
import json
import os
import subprocess
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import permutations
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest

from hegel_dual.adapters import PairedExecution
from hegel_dual.adapters.lean435_verifier import Lean435
from hegel_dual.core.betting import BettingProcess, TestAllocationRegistry
from hegel_dual.core.engine import revoke_dependency
from hegel_dual.core.schema import (
    ActionTuple, ClaimRecord, ContextRecord, CoreState, EvidenceStatus as S,
    ObservationRecord, StatisticalTestDescriptor,
)
from hegel_dual.diagnostics import suite
from hegel_dual.stage0 import k0_admission as admission, k0_catalog as catalog
from hegel_dual.stage0.authority import (
    CoherentFinitePopulationDesign, CostPlan, SingleWriterOwnershipError, SingleWriterStage0Authority,
)
from hegel_dual.stage0.structural_maps import (
    ArenaAClaim, ArenaAMap, ArenaBMap, claim_id, source_refutation, target_exclusion,
)


def _stage0_state():
    return CoreState(
        claims=(ClaimRecord("q", "src"), ClaimRecord("wrapper", "dst", claim_version="v2")),
        contexts=(ContextRecord("src", "d0"), ContextRecord("dst", "d1")),
    )


def _writer(d, root, **kwargs):
    return SingleWriterStage0Authority(d.experiment_id, _stage0_state(), lock_dir=root,
                                       allow_test_lock_dir=True, **kwargs)


def _stage0_contract(experiment_id, blocks=("a", "b"), j=1):
    return StatisticalTestDescriptor(
        experiment_id, j, "fixed", 1, "q", "v1", (None, None, None), "d0",
        "mean loss", 1, "fraction", Fraction(1, 10), 10, blocks, blocks, "predeclared",
    )


# Each interpreter starts with genuinely empty M0 tables. The winner keeps
# ownership until the other interpreter reports refusal, even on a slow host.
_STAGE0_RACER = """
import json, os, sys, time
import pytest
from fractions import Fraction
from pathlib import Path
from hegel_dual.controls.flat_exact import _ledgers
from hegel_dual.core.betting import _experiments
from hegel_dual.core.schema import ClaimRecord, ContextRecord, CoreState, StatisticalTestDescriptor
from hegel_dual.stage0.authority import SingleWriterOwnershipError, SingleWriterStage0Authority

root, experiment, crash = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
initial = CoreState((ClaimRecord("q", "src"),), (ContextRecord("src", "d0"),))
d = StatisticalTestDescriptor(experiment, 1, "fixed", 1, "q", "v1", (None, None, None), "d0",
    "loss", 1, "fraction", Fraction(1, 10), 10, ("a", "b"), ("a", "b"), "predeclared")
deadline = time.monotonic() + 10
def wait_for(condition):
    while not condition():
        if time.monotonic() >= deadline:
            raise TimeoutError("simultaneous entry barrier")
        time.sleep(0.005)

(root / f"ready-{os.getpid()}").touch()
wait_for(lambda: len(list(root.glob("ready-*"))) == 2)
try:
    writer = SingleWriterStage0Authority(experiment, initial, lock_dir=root, allow_test_lock_dir=True)
except SingleWriterOwnershipError as error:
    assert experiment not in _experiments and experiment not in _ledgers
    (root / "denied").touch()
    print(json.dumps([error.status, 0, 0]))
else:
    with writer:
        writer.allocate(d)
        writer.submit_statistical_observation(d, "a", 1)
        result = writer.submit_statistical_observation(d, "b", 1)
        wait_for((root / "denied").exists)
        print(json.dumps([result.verdict, writer.core_writes, writer.flat_writes]), flush=True)
        if crash:
            os._exit(0)
"""


@pytest.mark.parametrize("crash", [False, True], ids=["retired", "crashed"])
def test_stage0_two_interpreters_no_cold_restart(tmp_path, crash):
    experiment = "stage0:" + str(uuid4())

    def race(_):
        completed = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-c", _STAGE0_RACER,
             str(tmp_path), experiment, str(int(crash))],
            timeout=20, check=True, capture_output=True, text=True,
        )
        return json.loads(completed.stdout)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(race, range(2))) == [
            ["PROMOTION_DENIED", 0, 0], ["S_MINUS_STAT", 1, 1],
        ]
    marker = tmp_path / (sha256(experiment.encode()).hexdigest() + ".lock")
    before = marker.read_bytes()
    rows = [json.loads(line) for line in before.splitlines()]
    assert [r["active"] for r in rows] == ([True] if crash else [True, False])
    assert rows[0]["experiment_id"] == experiment and rows[0]["created_token"]
    assert (tmp_path / f'ready-{rows[0]["owner_pid"]}').exists()
    with pytest.raises(SingleWriterOwnershipError, match="PROMOTION_DENIED"):
        SingleWriterStage0Authority.recover(b"", expected_sha256=sha256(b"").hexdigest())
    with pytest.raises(SingleWriterOwnershipError, match="HOLD"):
        SingleWriterStage0Authority(experiment, lock_dir=tmp_path, allow_test_lock_dir=True)
    assert marker.read_bytes() == before


def test_stage0_fork_cannot_inherit_writer(tmp_path):
    d = _stage0_contract("stage0:" + str(uuid4()))
    with _writer(d, tmp_path) as writer:
        writer.allocate(d)
        worker = os.fork()
        if worker == 0:
            try:
                writer.submit_statistical_observation(d, "a", 1)
            except SingleWriterOwnershipError:
                os._exit(0)
            os._exit(1)
        assert os.waitpid(worker, 0) == (worker, 0)
        assert writer.submit_statistical_observation(d, "a", 1).verdict == "UNKNOWN"


def test_stage0_concurrent_workers_100_of_100(tmp_path):
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(100):
            d = _stage0_contract("stage0:" + str(uuid4()))
            with _writer(d, tmp_path) as writer:
                writer.allocate(d)
                assert writer.submit_statistical_observation(d, "a", 1).verdict == "UNKNOWN"
                ready = Barrier(2)

                def submit(_):
                    ready.wait(timeout=5)
                    return writer.submit_statistical_observation(d, "b", 1).verdict

                assert sorted(pool.map(submit, range(2))) == ["PROMOTION_DENIED", "S_MINUS_STAT"]
                assert writer.core_writes == writer.flat_writes == 1


def test_stage0_t2_04a_and_04b_immutable_binding(tmp_path):
    d = _stage0_contract("stage0:" + str(uuid4()))
    second = _stage0_contract(d.experiment_id, ("lost", "x", "y", "z"), j=2)
    with _writer(d, tmp_path) as writer:
        writer.allocate(d)
        writer.allocate(second)
        with pytest.raises(SingleWriterOwnershipError, match="PROMOTION_DENIED"):
            _writer(d, tmp_path)
        submit = writer.submit_statistical_observation
        for key, value in dict(
            experiment_id="other", test_index=2, variant_id="other", family_size=2,
            claim_id="wrapper", claim_version="v2", param_scope=("f", "p", "g"),
            context_digest="d1", estimand="alt", bound=2, units="scaled",
            null_p=Fraction(1, 11), stake_rule=1, block_universe=("b", "a"), reveal_order=("b", "a"),
        ).items():
            assert submit(replace(d, **{key: value}), "a", 1).verdict == "PROMOTION_DENIED"
        with pytest.raises(ValueError):
            replace(d, missingness_policy="post hoc")
        assert submit(d, "a", 1).verdict == "UNKNOWN"
        assert submit(d, "b", 1, claim_id="wrapper").verdict == "PROMOTION_DENIED"
        assert submit(second, "lost", 0).verdict == "UNKNOWN"
        substituted = BettingProcess(second.null_p, second.stake_rule, j=2, descriptor=second)
        for block in second.reveal_order:
            substituted = substituted.observe(1, block_id=block)
        assert substituted.alarm_triggered
        assert submit(second, "x", substituted).verdict == "PROMOTION_DENIED"
        assert submit(second, "lost", 1).verdict == "PROMOTION_DENIED"
        assert submit(second, "x", 1, raw_block_id="lost").verdict == "PROMOTION_DENIED"
        for block in ("x", "y", "z"):
            assert submit(second, block, 1).observation.bet.wealth == 0
        assert writer.core_writes == writer.flat_writes == 0
        assert submit(d, "b", 1).verdict == "S_MINUS_STAT"
        assert writer.core_writes == writer.flat_writes == 1


def test_stage0_episode_budgets_share_one_precommitted_ledger(tmp_path):
    d = _stage0_contract("stage0:" + str(uuid4()), tuple(str(i) for i in range(9)))
    other = _stage0_contract(d.experiment_id, ("0",), j=2)
    with _writer(d, tmp_path) as writer:
        writer.register_episode("fold2", _stage0_state())
        writer.allocate(d)
        writer.allocate(other, episode_id="fold2")
        submit = writer.submit_statistical_observation
        assert submit(d, "0", 1).spent == 3
        assert submit(other, "0", 1).verdict == "PROMOTION_DENIED"
        with pytest.raises(ValueError):
            writer.register_episode("fold3", _stage0_state())
        with pytest.raises(ValueError):
            writer.allocate(replace(other, test_index=3))
        with pytest.raises(ValueError):
            writer.declare_unavailable(1, "8")
        for block in d.reveal_order[1:7]:
            assert submit(d, block, 1).verdict == "S_MINUS_STAT"
        assert submit(d, "7", 1).verdict == "BUDGET_EXHAUSTED"
        assert writer.core_writes == writer.flat_writes == 6


def test_stage0_without_replacement_coherent_population(tmp_path):
    from hegel_dual.stage0.authority import INDEPENDENT_ENTROPY_COMMITTED, derive_committed_rng_tape

    frozen = sha256(b"precommitted predictor").hexdigest()
    eligible = ("a", "b", "c", "d")
    context = (None, "generic_finite_population", 1, "fixed")
    commitment = admission.canonical_semantic_hash(("generic_finite_commitment", 1, "fixed", eligible, frozen))
    plan = CoherentFinitePopulationDesign(
        ("a", "missing", "b", "c", "d"), frozen, null_p=Fraction(1, 2), unavailable_blocks=("missing",),
        randomization_mode=INDEPENDENT_ENTROPY_COMMITTED,
        test_index=1, variant_id="fixed", schedule_purpose="generic_finite_population", tape_context=context,
        randomization_entropy_hex="02"*32, commitment_digest=commitment,
        rng_tape=derive_committed_rng_tape(eligible, frozen, commitment, "02"*32, tape_context=context),
        committed_losses={"a": 0, "b": 1, "c": Fraction(1, 2), "d": 0},
    )
    assert plan.N_eligible == 4 and plan.eligible_blocks == ("a", "b", "c", "d")
    assert plan.reveal_order == replace(plan, raw_blocks=plan.eligible_blocks, unavailable_blocks=()).reveal_order
    assert plan.next_bound() == Fraction(1, 2)
    assert plan.next_bound([1]) == Fraction(1, 3)
    assert plan.next_bound([1, Fraction(1, 2)]) == Fraction(1, 4)
    assert plan.next_bound([0, 0, 0]) == 1
    with pytest.raises(FrozenInstanceError):
        plan.predictor_digest = "adaptive"
    for missing in (plan.raw_blocks, ("x",), ("a", "a")):
        with pytest.raises(ValueError):
            replace(plan, unavailable_blocks=missing)
    d = replace(_stage0_contract("stage0:" + str(uuid4()), plan.eligible_blocks),
                reveal_order=plan.reveal_order, null_p=plan.null_p, stake_rule=2)
    with _writer(d, tmp_path) as writer:
        with pytest.raises(ValueError):
            writer.allocate(replace(d, block_universe=plan.raw_blocks, reveal_order=plan.raw_blocks),
                            design=plan)
        writer.allocate(d, design=plan)
        submit = writer.submit_statistical_observation
        first, second, *_ = plan.reveal_order
        assert submit(d, second, 1, predictor_digest=frozen).verdict == "PROMOTION_DENIED"
        bet = submit(d, first, 1, predictor_digest=frozen).observation.bet
        assert bet.archive_only and bet.archive_size == 4 and bet.next_bound == Fraction(1, 3)
        with pytest.raises(ValueError):
            writer.declare_unavailable(1, second)
        for drift in ("adaptive", None):
            assert submit(d, second, 1, predictor_digest=drift).verdict == "PROMOTION_DENIED"
        bet = submit(d, second, Fraction(1, 2), predictor_digest=frozen).observation.bet
        assert bet.next_bound == Fraction(1, 4) and bet.wealth == Fraction(8, 3)


@pytest.mark.parametrize("target", ["missing", "replaced", "symlink", "journal", "truncated"])
def test_p0_02_lock_and_tombstone_survive_rotation(tmp_path, monkeypatch, target):
    from hegel_dual.stage0 import authority

    root = tmp_path / "trusted"
    monkeypatch.setattr(authority, "DEFAULT_STAGE0_LOCK_ROOT", root)
    d = _stage0_contract("stage0:" + str(uuid4()))
    with pytest.raises(ValueError, match="isolated tests"):
        SingleWriterStage0Authority(d.experiment_id, lock_dir=tmp_path / "untrusted")
    with SingleWriterStage0Authority(d.experiment_id, _stage0_state()) as writer:
        writer.allocate(d)
        pair = writer._episodes["default"]
        marker = writer._path
        journal = root / "_tombstones.jsonl"
        assert marker.parent == root
        assert json.loads(journal.read_bytes())["experiment_id"] == d.experiment_id
        if target == "truncated":
            journal.write_bytes(b"")
        elif target == "missing":
            marker.unlink()
        else:
            path = journal if target == "journal" else marker
            old = path.rename(tmp_path / "rotated")
            if target == "symlink":
                path.symlink_to(old)
            else:
                path.write_bytes(old.read_bytes() if path == journal else b"")
        with pytest.raises(SingleWriterOwnershipError, match="HOLD") as error:
            writer.submit_statistical_observation(d, "a", 1)
        if target == "missing":
            assert "lock missing" in str(error.value)
        assert not pair.state.evidence and not pair.flat.evidence_tbl and not writer._registry.consumed_blocks
    # Use a fresh interpreter so the permanent registration is the only barrier.
    probe = """
import sys
import pytest
from pathlib import Path
from hegel_dual.stage0.authority import SingleWriterOwnershipError, SingleWriterStage0Authority
try:
    SingleWriterStage0Authority(sys.argv[1], lock_dir=Path(sys.argv[2]), allow_test_lock_dir=True)
except SingleWriterOwnershipError as exc:
    assert exc.status == "HOLD"
else:
    raise AssertionError("reopened damaged lock")
"""
    subprocess.run([sys.executable, "-B", "-W", "error", "-c", probe, d.experiment_id, str(root)],
                   check=True, timeout=10)


def test_p0_02_custom_root_rejected_outside_pytest(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    d = _stage0_contract("stage0:" + str(uuid4()))
    with pytest.raises(ValueError, match="isolated tests"):
        _writer(d, tmp_path / "alternate")
    assert not (tmp_path / "alternate").exists()
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "")
    with pytest.raises(ValueError, match="isolated tests"):
        _writer(d, tmp_path / "alternate")
    # Non-pytest subprocesses cannot unlock custom roots with empty or spoofed env vars.
    probe = """
import sys
from pathlib import Path
from hegel_dual.stage0.authority import SingleWriterStage0Authority
try:
    SingleWriterStage0Authority(sys.argv[1], lock_dir=Path(sys.argv[2]), allow_test_lock_dir=True)
except ValueError as exc:
    assert "isolated tests" in str(exc)
else:
    raise AssertionError("custom lock dir accepted without pytest loaded")
"""
    for env_val in ("", "spoof::test"):
        env = {**os.environ, "PYTEST_CURRENT_TEST": env_val}
        subprocess.run([sys.executable, "-B", "-W", "error", "-c", probe, d.experiment_id,
                        str(tmp_path / "spoof")], check=True, timeout=10, env=env)
        assert not (tmp_path / "spoof").exists()


@pytest.mark.parametrize(("damage", "reason"), [
    ("root", "lock root replaced"), ("truncate", "journal truncated"),
    ("stat", "invalid ownership record"), ("closed", "invalid ownership record"),
])
def test_p0_02_pinned_root_and_tombstone_retire_before_observation(tmp_path, monkeypatch, damage, reason):
    import fcntl

    root = tmp_path / "trusted"
    d = _stage0_contract("stage0:" + str(uuid4()))
    with _writer(replace(d, experiment_id="stage0:" + str(uuid4())), root):
        pass
    with _writer(d, root) as writer:
        writer.allocate(d)
        pair = writer._tests[1]
        for fd in (writer._dir_fd, writer._tomb_fd):
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY
        if damage == "root":
            # Keep all record inodes unchanged to isolate replacement of the directory.
            old = root.rename(tmp_path / "rotated")
            root.mkdir()
            for entry in old.iterdir():
                (root / entry.name).hardlink_to(entry)
        elif damage == "truncate":
            # Preserve the active writer's entire marker while dropping earlier entries.
            writer._tomb_path.write_bytes(writer._path.read_bytes())
        elif damage == "closed":
            os.close(writer._tomb_fd)
        else:
            original = os.lstat

            def fail_stat(path, *args, **kwargs):
                if path == root:
                    raise OSError("stat failed")
                return original(path, *args, **kwargs)

            monkeypatch.setattr(os, "lstat", fail_stat)
        with pytest.raises(SingleWriterOwnershipError, match="HOLD: " + reason):
            writer.submit_statistical_observation(d, "a", 1)
        assert not pair.state.evidence and not pair.flat.evidence_tbl and not writer._registry.consumed_blocks
        for fd in (writer._dir_fd, writer._tomb_fd, writer._journal_fd, writer._fd):
            with pytest.raises(OSError):
                os.fstat(fd)
        with pytest.raises(SingleWriterOwnershipError, match="HOLD: writer closed"):
            writer.submit_statistical_observation(d, "a", 1)


def test_p0_02_claim_survives_alternate_root_and_journal_loss(tmp_path):
    d = _stage0_contract("stage0:" + str(uuid4()))
    with _writer(d, tmp_path) as writer:
        with pytest.raises(SingleWriterOwnershipError, match="HOLD: experiment already claimed"):
            _writer(d, tmp_path / "alternate")
        writer.allocate(d)
    writer._path.unlink()
    writer._tomb_path.write_bytes(b"")
    with pytest.raises(SingleWriterOwnershipError, match="HOLD: experiment already claimed"):
        _writer(d, tmp_path)


def test_p0_02_retired_tombstone_survives_unlink_and_other_ids(tmp_path):
    d = _stage0_contract("stage0:" + str(uuid4()))
    other = replace(d, experiment_id="stage0:" + str(uuid4()))
    with _writer(d, tmp_path) as writer, _writer(other, tmp_path) as second:
        second.allocate(other)
        writer.allocate(d)
    writer._path.unlink()
    with pytest.raises(SingleWriterOwnershipError, match="HOLD"):
        _writer(d, tmp_path)
    entries = [json.loads(r) for r in (tmp_path / "_tombstones.jsonl").read_text().splitlines()]
    assert [r["active"] for r in entries if r["experiment_id"] == d.experiment_id] == [True, False]


def _finite_contract():
    from hegel_dual.stage0.authority import INDEPENDENT_ENTROPY_COMMITTED, derive_committed_rng_tape

    blocks = ("c", "a", "b")
    context = ("generic", "generic_finite_population", 1, "fixed")
    commitment = admission.canonical_semantic_hash(("generic_finite_commitment", 1, "fixed", blocks, "frozen"))
    plan = CoherentFinitePopulationDesign(
        blocks, "frozen", null_p=Fraction(1, 10), randomization_mode=INDEPENDENT_ENTROPY_COMMITTED,
        test_index=1, variant_id="fixed", schedule_purpose="generic_finite_population",
        protocol_version="generic", tape_context=context,
        randomization_entropy_hex="ab"*32, commitment_digest=commitment,
        rng_tape=derive_committed_rng_tape(blocks, "frozen", commitment, "ab"*32, tape_context=context),
        committed_losses={k: Fraction(1, 5) for k in blocks})
    d = replace(_stage0_contract("stage0:" + str(uuid4()), blocks), reveal_order=plan.reveal_order)
    return d, plan


def test_p0_03_mandatory_complete_loss_commitment_precedes_randomization(tmp_path):
    d, design = _finite_contract()
    for invalid in (None, {"a": 0, "b": 1}, {"a": 0, "b": 1, "c": 2},
                    {"a": 0, "b": 1, "c": 0, "extra": 0}):
        with pytest.raises(ValueError):
            replace(design, committed_losses=invalid)
    table = {"c": Decimal("0.2"), "a": 0, "b": 1}
    frozen = replace(design, raw_blocks=("c", "a", "b"), committed_losses=table)
    table["a"] = 1
    assert frozen.committed_losses == (("a", Fraction(0)), ("b", Fraction(1)), ("c", Fraction(1, 5)))
    assert admission.canonical_semantic_hash(frozen) != admission.canonical_semantic_hash(
        replace(frozen, committed_losses=table))
    with _writer(d, tmp_path) as writer:
        writer.allocate(d, design=design)
        for loss in (1, Decimal("0.2000000000001"), True, "0.2", float("inf"), Decimal("NaN")):
            denied = writer.submit_statistical_observation(d, d.reveal_order[0], loss,
                                                          predictor_digest="frozen")
            assert denied.verdict == "PROMOTION_DENIED" and denied.charged == 0
        assert not writer._registry.consumed_blocks
        assert writer.core_writes == writer.flat_writes == 0


def test_p0_03_detached_events_and_frozen_loss_table(tmp_path):
    d, design = _finite_contract()
    with pytest.raises(ValueError):
        replace(design, committed_losses={"a": 1})
    with _writer(d, tmp_path) as writer:
        writer.allocate(d, design=design)
        first, second, third = d.reveal_order
        submit = writer.submit_statistical_observation
        assert submit(d, first, 1, predictor_digest="frozen").verdict == "PROMOTION_DENIED"
        almost = submit(d, first, 0.2000000000004, predictor_digest="frozen")
        assert almost.verdict == "PROMOTION_DENIED"
        assert not writer._registry.consumed_blocks
        value = Fraction(1, 5)
        event = submit(d, first, value, predictor_digest="frozen")
        live = writer._tests[1].state.audit[-1]
        assert event == live and event is not live
        assert event.observation is not live.observation and event.observation.bet is not live.observation.bet
        detached = event.observation.bet.descriptor
        assert detached is not writer._registry.descriptors[1]
        altered = replace(d, reveal_order=(first, third, second))
        for name in ("reveal_order", "descriptor_digest"):
            object.__setattr__(detached, name, getattr(altered, name))
        object.__setattr__(design, "predictor_digest", "other")
        assert submit(detached, third, value, predictor_digest="frozen").verdict == "PROMOTION_DENIED"
        assert submit(d, second, value, predictor_digest="other").verdict == "PROMOTION_DENIED"
        assert submit(d, second, value, predictor_digest="frozen").observation.bet.n == 2


@pytest.mark.parametrize("tamper", ["descriptor", "design"])
def test_p0_03_commitment_tampering_retires_without_writes(tmp_path, tamper):
    d, design = _finite_contract()
    with _writer(d, tmp_path) as writer:
        writer.allocate(d, design=design)
        pair = writer._tests[1]
        if tamper == "descriptor":
            changed = replace(d, variant_id="different")
            for field in ("variant_id", "descriptor_digest"):
                object.__setattr__(writer._registry.descriptors[1], field, getattr(changed, field))
        else:
            object.__setattr__(writer._designs[1], "predictor_digest", "other")
        with pytest.raises(SingleWriterOwnershipError, match="HOLD: tampered contract commitment"):
            writer.submit_statistical_observation(d, d.reveal_order[0], 1)
        with pytest.raises(SingleWriterOwnershipError, match="HOLD"):
            writer.allocate(replace(d, test_index=2))
        assert not pair.state.evidence and not pair.flat.evidence_tbl and not writer._registry.consumed_blocks


@pytest.mark.parametrize("costs", [(16, 0, 2), (16, 1, 0), (0, 1, 2), (2, 3, 2)])
def test_p0_04_offer_and_probe_costs_are_mandatory(costs):
    budget, fixed, probe = costs
    with pytest.raises(ValueError):
        CostPlan(budget, fixed, probe)
    with pytest.raises(ValueError):
        admission.prospective_crossing_power({1: 1}, budget=budget, fixed_cost=fixed, probe_cost=probe)


@pytest.mark.parametrize("plan", [CostPlan(), CostPlan(25), CostPlan(21, 3, 3), CostPlan(1)])
def test_p0_04_runtime_matches_exact_prospective_horizon(tmp_path, plan):
    z = Fraction(4, 25)
    power = admission.prospective_crossing_power({z: 1}, p=Fraction(1, 10), stake=10, j=1,
                                                budget=plan.budget, fixed_cost=plan.fixed_cost,
                                                probe_cost=plan.probe_cost)
    assert power.n == plan.max_probes
    assert power.power == int(plan.max_probes >= 8)
    blocks = tuple(map(str, range(power.n + 1)))
    d = _stage0_contract("stage0:" + str(uuid4()), blocks)
    with _writer(d, tmp_path, cost_plan=plan) as writer:
        writer.allocate(d)
        pair = writer._tests[1]
        assert pair.state.budget.remaining == max(0, plan.budget - plan.fixed_cost)
        assert pair.state.budget.spent == pair.flat.budgets_tbl["episode"]
        for i, block in enumerate(blocks[:-1], 1):
            event = writer.submit_statistical_observation(d, block, z)
            assert event.spent == plan.fixed_cost + i * plan.probe_cost
            assert event.verdict == ("UNKNOWN" if i < 8 else "S_MINUS_STAT")
            assert event.observation.bet.wealth == Fraction(8, 5) ** i
        before = writer._registry.checkpoint()
        exhausted = writer.submit_statistical_observation(d, blocks[-1], z)
        assert exhausted.verdict == "BUDGET_EXHAUSTED" and not exhausted.charged
        assert writer._registry.checkpoint() == before
        assert writer.core_writes == writer.flat_writes == max(0, power.n - 7)
        if plan == CostPlan():
            assert power.n == 7 and power.status == "HOLD" and not writer.core_writes


def test_p0_01_fresh_interpreter_cannot_create_or_recover_stage0(tmp_path):
    from hegel_dual.controls.flat_exact import _ledgers
    from hegel_dual.core.betting import _experiments

    d = _stage0_contract("stage0:" + str(uuid4()))
    with pytest.raises(ValueError):
        SingleWriterStage0Authority(str(uuid4()), lock_dir=tmp_path, allow_test_lock_dir=True)
    with pytest.raises(PermissionError):
        TestAllocationRegistry(d.experiment_id)
    assert d.experiment_id not in _experiments and d.experiment_id not in _ledgers
    probe = """
import sys
from hashlib import sha256
from hegel_dual.controls.flat_exact import FlatAllocationLedger, _ledgers
from hegel_dual.core.betting import AllocationTape, TestAllocationRegistry, _experiments
experiment, checkpoint = sys.argv[1], sys.stdin.buffer.read()
for attempt in (
    lambda: TestAllocationRegistry(experiment),
    lambda: TestAllocationRegistry.recover(checkpoint, expected_sha256=sha256(checkpoint).hexdigest()),
    lambda: FlatAllocationLedger(AllocationTape(object(), experiment)),
):
    try:
        attempt()
    except (PermissionError, ValueError):
        assert experiment not in _experiments and experiment not in _ledgers
    else:
        raise AssertionError("admitted without a writer")
"""
    with _writer(d, tmp_path) as writer:
        writer.allocate(d)
        writer.submit_statistical_observation(d, "a", 1)
        checkpoint = writer._registry.checkpoint()
        cmd = [sys.executable, "-B", "-W", "error", "-c", probe, d.experiment_id]
        subprocess.run(cmd, input=checkpoint, check=True, timeout=10)
        with pytest.raises(PermissionError):
            TestAllocationRegistry.recover(checkpoint, expected_sha256=sha256(checkpoint).hexdigest())
        assert writer.submit_statistical_observation(d, "b", 1).verdict == "S_MINUS_STAT"
        assert writer.core_writes == writer.flat_writes == 1
    subprocess.run(cmd, input=checkpoint, check=True, timeout=10)


def test_p0_01_live_forked_and_closed_handles_cannot_bypass_writer(tmp_path):
    from hegel_dual.controls.flat_exact import FlatAllocationLedger, flat_step

    d = _stage0_contract("stage0:" + str(uuid4()))
    with _writer(d, tmp_path) as writer:
        writer.allocate(d)
        registry, pair = writer._registry, writer._episodes["default"]
        action = ActionTuple("REQUEST_PROBE", "q", probe_slot="a")
        obs = ObservationRecord(probe_slot="a", bet=registry.current(1).observe(1, block_id="a"))
        before = registry.checkpoint()

        def check_denied():
            for attempt in (
                lambda: TestAllocationRegistry(d.experiment_id),
                lambda: registry.allocate(replace(d, test_index=2)),
                lambda: registry.declare_unavailable(1, "a"),
                lambda: registry.observe(1, "a", 1),
                lambda: registry._admit(obs.bet),
                lambda: FlatAllocationLedger.for_experiment(replace(registry.tape)),
                lambda: pair.flat.allocation.sync(registry.tape),
                lambda: flat_step(pair.flat, action, obs, "direct", tape=registry.tape, cost_plan=writer.cost_plan),
                lambda: PairedExecution(pair.state, cost_plan=writer.cost_plan),
                lambda: pair.commit(action, obs, "direct", registry=registry),
            ):
                with pytest.raises(PermissionError):
                    attempt()
            assert registry.checkpoint() == before
            assert not pair.state.evidence and not pair.flat.evidence_tbl

        check_denied()
        # Fork inside the authorized interval to inherit even the active thread ID.
        with writer._locked(), writer._transition():
            pid = os.fork()
            if pid == 0:
                try:
                    check_denied()
                except BaseException:
                    os._exit(1)
                os._exit(0)
            assert os.waitpid(pid, 0) == (pid, 0)
    check_denied()


def test_p1_01_allocation_listener_failure_retires_writer(tmp_path):
    d = _stage0_contract("stage0:" + str(uuid4()))
    with _writer(d, tmp_path) as writer:
        writer.allocate(d)
        pair = writer._episodes["default"]
        original = writer._registry.checkpoint()
        for invalid in (d, replace(d, test_index=2, claim_version="foreign")):
            with pytest.raises(ValueError):
                writer.allocate(invalid)
            assert writer._registry.checkpoint() == original
        writer._registry.subscribe(lambda tape: False)
        with pytest.raises(SingleWriterOwnershipError, match="HOLD"):
            writer.allocate(replace(d, test_index=2))
        with pytest.raises(SingleWriterOwnershipError, match="HOLD"):
            writer.submit_statistical_observation(d, "a", 1)
        assert not pair.state.evidence and not pair.flat.evidence_tbl
    with pytest.raises(SingleWriterOwnershipError, match="HOLD"):
        SingleWriterStage0Authority(d.experiment_id, lock_dir=tmp_path, allow_test_lock_dir=True)


@pytest.mark.parametrize("fault", ["step", "flat_step", "parity"])
def test_p1_01_crossing_failure_publishes_neither_transition(tmp_path, monkeypatch, fault):
    from hegel_dual import adapters

    d = _stage0_contract("stage0:" + str(uuid4()))
    with _writer(d, tmp_path) as writer:
        writer.allocate(d)
        assert writer.submit_statistical_observation(d, "a", 1).verdict == "UNKNOWN"
        pair = writer._episodes["default"]
        state, flat = pair.state, pair.flat
        target = "step" if fault == "step" else "flat_step"
        transition = getattr(adapters, target)

        def inject(*args, **kwargs):
            candidate, event = transition(*args, **kwargs)
            assert event.verdict == "S_MINUS_STAT"
            if fault == "parity":
                return replace(candidate, evidence_tbl={}), event
            raise RuntimeError("failure after candidate crossing")

        monkeypatch.setattr(adapters, target, inject)
        with pytest.raises(SingleWriterOwnershipError, match="HOLD") as error:
            writer.submit_statistical_observation(d, "b", 1)
        assert isinstance(error.value.__cause__, AssertionError if fault == "parity" else RuntimeError)
        assert pair.state is state and pair.flat is flat
        assert not state.evidence and not flat.evidence_tbl
        assert writer._registry.admitted[1].process.n == flat.allocation.alloc_admitted_tbl[1] == 1
        with pytest.raises(SingleWriterOwnershipError, match="HOLD"):
            writer.submit_statistical_observation(d, "b", 1)


def test_p1_01_interrupt_immediately_before_single_pair_publication(tmp_path):
    d = _stage0_contract("stage0:" + str(uuid4()))
    with _writer(d, tmp_path) as writer:
        writer.allocate(d)
        assert writer.submit_statistical_observation(d, "a", 1).verdict == "UNKNOWN"
        pair = writer._episodes["default"]
        original = pair._pair
        commit = PairedExecution.commit.__code__
        stores = [op for op in dis.get_instructions(commit) if op.opname == "STORE_ATTR"]
        assert [op.argval for op in stores] == ["_pair"]

        def interrupt(frame, event, arg):
            if frame.f_code is commit:
                frame.f_trace_opcodes = True
                if event == "opcode" and frame.f_lasti == stores[0].offset:
                    assert frame.f_locals["event"].verdict == "S_MINUS_STAT"
                    raise KeyboardInterrupt
                return interrupt

        previous = sys.gettrace()
        try:
            sys.settrace(interrupt)
            with pytest.raises(SingleWriterOwnershipError, match="HOLD") as error:
                writer.submit_statistical_observation(d, "b", 1)
        finally:
            sys.settrace(previous)
        assert isinstance(error.value.__cause__, KeyboardInterrupt)
        assert pair._pair is original and not pair.state.evidence and not pair.flat.evidence_tbl
        with pytest.raises(SingleWriterOwnershipError, match="HOLD"):
            writer.submit_statistical_observation(d, "b", 1)


def _check_transport(mapping, witness, invalid):
    claims = tuple(ClaimRecord(claim_id(s), "ctx") for s in (mapping.source, mapping.target))
    pair = PairedExecution(CoreState(claims, (ContextRecord("ctx", "v1"),)))
    receipt = source_refutation(mapping.source, witness, "v1")
    event = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", claims[0].claim_id),
                        ObservationRecord(receipt=receipt), "source")
    assert event.verdict == S.T_MINUS_C0
    eid = event.evidence_id
    assert target_exclusion(mapping, pair.state, eid, invalid) is None
    revoked = revoke_dependency(pair.state, eid)
    assert target_exclusion(mapping, revoked, eid, witness) is None
    exclusion = target_exclusion(mapping, pair.state, eid, witness)
    assert exclusion and exclusion.dependencies == ((eid, pair.state.evidence[0].version),)
    action = ActionTuple("REUSE_WITNESS", claims[1].claim_id, eid, exclusion.receipt_id)
    assert pair.commit(action, ObservationRecord(receipt=exclusion), "transport").verdict == S.T_MINUS_C0


def test_p2_01_equivalent_claims_share_one_identity():
    a = ArenaAClaim("voltage", (1, 2, 3), "Hz", -2, 3, 1, (1, 3))
    b = replace(a, domain=(Fraction(3), Fraction(2), Fraction(1)),
                slope=Fraction(-2), intercept=Fraction(3), lower=Fraction(1),
                guard=(Fraction(1), Fraction(3)))
    assert a == b and claim_id(a) == claim_id(b)
    assert all(type(v) is Fraction for v in (*a.domain, *a.guard, a.slope, a.intercept, a.lower))
    with pytest.raises(ValueError, match="duplicate"):
        replace(a, domain=(1, Fraction(1), 3))


def test_p2_01_redundant_guards_and_inactive_points_cannot_create_exclusions():
    base = ArenaAClaim("voltage", (1, 2, 3), "Hz", -1000, 1500)
    restricted = replace(base, guard=(2, 3))
    wide = replace(base, guard=(1, 3))
    assert restricted.effective_domain() == (2, 3)
    assert claim_id(restricted) != claim_id(wide) == claim_id(base)
    _check_transport(ArenaAMap(restricted, wide, "SCOPE_RESTRICTION"), 2, 1)
    padded = replace(restricted, domain=(1, 2, 3, 99))
    for mapping in (
        ArenaAMap(replace(base, guard=(0, 10)), base, "SCOPE_RESTRICTION"),
        ArenaAMap(restricted, padded, "DOMAIN_INCLUSION"),
    ):
        key = claim_id(mapping.source)
        assert mapping.verify() and key == claim_id(mapping.target)
        pair = PairedExecution(CoreState((ClaimRecord(key, "ctx"),), (ContextRecord("ctx", "v1"),)))
        receipt = source_refutation(mapping.source, 2, "v1")
        event = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", key), ObservationRecord(receipt=receipt), "src")
        assert event.verdict == S.T_MINUS_C0
        assert target_exclusion(mapping, pair.state, event.evidence_id, 2) is None


def test_positive_arena_a_structure_and_live_source():
    source = ArenaAClaim("voltage", (1, 2, 3), "Hz", -1000, 1500)
    larger = replace(source, domain=(1, 2, 3, 4))
    inclusion = ArenaAMap(source, larger, "DOMAIN_INCLUSION")
    assert inclusion.verify()
    assert not ArenaAMap(larger, source, "DOMAIN_INCLUSION").verify()
    # A denial on the shared point 2 does not establish full inclusion.
    missing = replace(larger, domain=(2, 3, 4))
    assert not replace(inclusion, target=missing).verify()
    assert not replace(inclusion, source=replace(source, domain=())).verify()
    assert not replace(inclusion, kind="counterexample").verify()
    assert not replace(inclusion, target=replace(larger, intercept=0)).verify()
    restricted = replace(source, guard=(2, 3))
    wide = replace(source, guard=(1, 3))
    assert ArenaAMap(restricted, wide, "SCOPE_RESTRICTION").verify()
    assert not ArenaAMap(wide, restricted, "SCOPE_RESTRICTION").verify()
    assert not ArenaAMap(replace(source, guard=(4, 5)), wide, "SCOPE_RESTRICTION").verify()
    forbidden = replace(source, input_field="target_refutation")
    assert not ArenaAMap(forbidden, forbidden, "SCOPE_RESTRICTION").verify()
    scaled = replace(source, unit="kHz", slope=-1, intercept=Fraction(3, 2))
    conversion = ArenaAMap(source, scaled, "DIMENSIONAL_UNIT_IDENTITY")
    assert conversion.verify()
    assert not replace(conversion, target=replace(scaled, unit="kW")).verify()
    assert not replace(conversion, target=replace(scaled, lower=1)).verify()
    with pytest.raises(ValueError, match="exact rational"):
        replace(scaled, intercept=1.5)
    _check_transport(inclusion, 2, 1)


def test_positive_arena_b_kernel_and_no_ex_falso():
    a = "∀ n, min n 1 = n"
    b = "∀ n, min n 1 + 1 = n + 1"
    mapping = ArenaBMap(a, b, "fun hB n => Nat.succ.inj (hB n)")
    assert mapping.verify()
    # This passes the syntactic filter but fails in the Lean kernel.
    assert not replace(mapping, source="∀ n, min n 1 = n + 2").verify()
    assert not replace(mapping, target="¬ (" + b + ")").verify()
    not_b = "fun h => Nat.succ_ne_self 2 (Eq.symm (h 2))"
    vacuous = f"fun hB n => False.elim (({not_b} : ¬ ({b})) hB)"
    assert Lean435("B1").verify(mapping.implication, vacuous)["passed"]
    for proof in (
        "fun hB => absurd hB notB",
        vacuous,
        "fun hB n => nomatch notB hB",
        "fun hB n => by contradiction",
        "fun hB n => Nat.succ.inj (by exact hB n)",
        "fun hB n => by decide",
        "fun hB n => notA.elim (hB n)",
    ):
        assert not replace(mapping, proof=proof).verify()
    _check_transport(mapping, "fun h => Nat.succ_ne_self 1 (Eq.symm (h 2))", "fun _ => True.intro")


def test_k0_frozen_arena_a_catalog():
    sources = catalog.ARENA_A_SOURCES
    assert len(catalog.ARENA_A_PRIMARY) == 8 and len(catalog.ARENA_A_RESERVES) == 2
    assert tuple(s.rank for s in sources) == (*"12345678", "R1", "R2")
    assert tuple(s.name for s in sources) == (
        "Sandia PV-IV-EL", "UConn–ISU–ILCC Battery Aging", "UCI Concrete Compressive Strength",
        "UCI Hydraulic Systems", "UCI Gas Sensor Array Drift", "UCI Fan Accelerometer",
        "UCI Beijing Multi-Site Air Quality", "CAMELS-GB v2", "UCI ElectricityLoadDiagrams",
        "UCI UJIIndoorLoc",
    )
    fields = (
        ("IV Data.zip", "forward-sweep", "Model", "0.75 * V_max_cal_median", "Pmp"),
        ("rpt_data.zip", "Q_rem", "Condition_ID", "median_cal_cycle", "EOL"),
        ("165", "strength", "K = 24", "age_days > 28", "mix recipe"),
        ("447", "TS1", "pump_leak", "accumulator < 130", "20..59"),
        ("270", "S1_f1", "Batch 1..10", "Batch >= 7", "S1_f2..S1_f8"),
        ("846", "RMS", "wconfid", "pctid >= 75", "single-fan"),
        ("501", "PM2.5", "4-station", "{11, 12, 1, 2}", "PM10"),
        ("10.5285/", "discharge_spec", "Oct–Sep", "{11, 12, 1, 2, 3}", "simulated_*"),
        ("321", "peak load", "16 deterministic", "{6, 7, 8, 12, 1, 2}", "DST"),
        ("310", "RSSI", "SPACEID", "FLOOR >= 3", "+100"),
    )
    for source, expected in zip(sources, fields, strict=True):
        actual = (source.version, source.primary_response, source.grouping_key,
                  source.challenge_regime, " ".join(source.mandatory_exclusions))
        assert all(marker in value for marker, value in zip(expected, actual, strict=True))
        assert source.field_aliases and all(aliases for _, aliases in source.field_aliases)
    assert dict(sources[0].field_aliases)["model"] == ("Model", "Module_Model", "Brand")
    with pytest.raises(FrozenInstanceError):
        sources[0].name = "other"


def test_k0_arena_a_first_eligible_replacement_or_hold():
    code = catalog.AdmissionCode

    def choose(rejected):
        return catalog.select_arena_a(
            lambda s: code.REJ_SCHEMA_MISSING if s.rank in rejected else code.ELIG_PASS)

    assert choose(set()).selected == catalog.ARENA_A_PRIMARY
    assert [s.rank for s in choose({"1", "2"}).selected] == [*"345678", "R1", "R2"]
    assert choose({"1", "R1"}).selected[-1].rank == "R2"
    exhausted = choose({"1", "R1", "R2"})
    assert exhausted.status == "HOLD" and exhausted.code == code.REJ_EXHAUSTED_ROSTER_HOLD
    assert tuple(s for s, _ in exhausted.attempts) == catalog.ARENA_A_SOURCES
    paused = catalog.select_arena_a(lambda s: catalog.DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL)
    assert paused.status == "HOLD" and len(paused.attempts) == 1
    with pytest.raises(ValueError):
        catalog.select_arena_a(lambda s: "UNDERPOWERED")


def test_p1_02_frozen_external_catalog_and_fixed_reserves():
    code = catalog.AdmissionCode
    frozen = (
        ("Batteries.Data.Vector.Lemmas", "Batteries.Data.BinaryHeap.Lemmas", "Batteries.Data.Array.Scan",
         "Mathlib.Data.List.GetD"),
        ("Batteries.Data.AssocList.Lemmas", "Batteries.Data.PairingHeap",
         "Batteries.Data.BinomialHeap.Basic", "Mathlib.Data.Finmap"),
        ("Batteries.Recycling.RBTree.Lemmas", "Batteries.Recycling.RBTree.WF",
         "Batteries.Recycling.RBTree.Alter", "Mathlib.Data.Int.ModEq"),
        ("Batteries.Data.Fin.Lemmas", "Batteries.Data.Fin.Fold", "Batteries.Data.Fin.Coding",
         "Mathlib.Order.Interval.Finset.Nat"),
        ("Batteries.Data.List.Perm", "Batteries.Data.List.Interleave", "Batteries.Data.List.Count",
         "Mathlib.Data.ZMod.Defs"),
    )
    for family, names in zip(catalog.ARENA_B_CLASSES, frozen, strict=True):
        assert family.primary_modules == names[:3] and family.reserve_module == names[-1]
        assert [c.rank for c in family.candidates] == [1, 2, 3, 4]
        for candidate in family.candidates:
            assert candidate.tag == "v4.35.0" and candidate.license == "Apache-2.0"
            repo = "mathlib4" if candidate.rank == 4 else "batteries"
            assert candidate.repository == "leanprover-community/" + repo

    def screen(candidate, claimed):
        if candidate.class_rank == 3 and candidate.rank < 4:
            return code.REJ_ELAB_FAIL, ()
        return code.ELIG_PASS, ("Batteries.Tactic.Helper", "Batteries.Data.Shared")

    roster = catalog.select_arena_b(screen)
    assert roster.status == "PASS" and not roster.verified
    assert [c.rank for c in roster.selected] == [1, 1, 4, 1, 1]
    exhausted = catalog.select_arena_b(lambda c, claimed: (code.REJ_UNAVAILABLE, ()))
    assert exhausted.status == "HOLD" and exhausted.code == code.REJ_EXHAUSTED_ROSTER_HOLD
    assert len(exhausted.attempts) == 4


def test_p1_03_mutual_import_family_root_and_bidirectional_proof_independence():
    lineage = catalog.FamilyLineage
    first = catalog.ARENA_B_CLASSES[0].candidates[0].module
    second = catalog.ARENA_B_CLASSES[1].candidates[0].module
    shared = frozenset({"Batteries.Tactic.Helper", "Batteries.Util.B", "Batteries.WF",
                        "Batteries.Logic", "Batteries.Control.C", "Batteries.Data.Other"})
    a = lineage(first, shared, frozenset({"A.test"}), frozenset({"A.dependency"}))
    b = lineage(second, shared, frozenset({"B.test"}), frozenset({"B.dependency"}))
    assert not catalog.lineage_conflicts(a, (b,))
    assert a.data_imports == {"Batteries.Data.Other"}
    conflicts = (
        (a, replace(b, module_imports=shared | {first})),
        (replace(a, module_imports=shared | {second}), b),
        (a, replace(b, transitive_used_consts=frozenset({"A.test"}))),
        (replace(a, transitive_used_consts=frozenset({"B.test"})), b),
    )
    assert catalog.lineage_conflicts(lineage("Mathlib.Data.Vector.Basic"), (a,))
    for earlier, later in conflicts:
        def screen(candidate, claimed):
            family = {first: earlier, second: later}.get(candidate.module, lineage(candidate.module))
            return catalog.AdmissionCode.ELIG_PASS, family

        roster = catalog.select_arena_b(screen)
        assert roster.attempts[1][1] == catalog.AdmissionCode.REJ_DEPENDENCY_OVERLAP
        assert roster.selected[1].rank == 2
        assert catalog.lineage_conflicts(earlier, (later,))


def test_k0_append_only_admission_log(tmp_path):
    code = catalog.AdmissionCode
    assert {c.value for c in code} == {
        "FETCH_OK", "ELIG_PASS", "REJ_LICENSE", "REJ_UNAVAILABLE", "REJ_HASH_MISMATCH", "REJ_NON_MEASURED",
        "REJ_SCHEMA_MISSING", "REJ_INSUFFICIENT_GROUPS", "REJ_EMPTY_REGION", "REJ_DEPENDENCY_OVERLAP",
        "REJ_ELAB_FAIL", "REJ_CHALLENGE_TYPE_MISMATCH", "REJ_EXHAUSTED_ROSTER_HOLD",
    }
    path = tmp_path / "attempts.jsonl"
    url = "https://example.invalid/file"
    first = catalog.AppendOnlyAdmissionLog(path).append("1", url, None, None, code.REJ_UNAVAILABLE)
    prefix = path.read_bytes()
    log = catalog.AppendOnlyAdmissionLog(path)
    log.append("R1", url, "a" * 64, 55, code.ELIG_PASS, tag="v1", detail="line\nbreak")
    assert path.read_bytes().startswith(prefix)
    failed, passed = map(json.loads, path.read_text().splitlines())
    assert failed["code"] == "REJ_UNAVAILABLE" and failed["timestamp"]
    assert passed["url"] == url and passed["bytes"] == 55 and passed["tag"] == "v1"
    assert passed["sha256"] == "a" * 64 and passed["code"] == "ELIG_PASS"
    with pytest.raises(FrozenInstanceError):
        first.code = code.ELIG_PASS
    with pytest.raises(ValueError):
        log.append("R2", url, None, None, code.ELIG_PASS)
    assert len(path.read_text().splitlines()) == 2


class _HTTPBody(BytesIO):
    def __init__(self, data=b"", *, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = headers


def _mock_download(tmp_path, responses, **options):
    calls, pauses = [], []

    def opener(request, *, timeout):
        calls.append((request.get_method(), request.get_header("Range"), timeout))
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    receipt = admission.download(
        "https://example.invalid/artifact.zip", tmp_path / "artifact.zip", source="1", tag="v1",
        expected_sha256=options.pop("expected_sha256", sha256(b"abcdef").hexdigest()),
        log=catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl"), opener=opener,
        sleep=pauses.append, timeout=7, **options)
    row = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[-1])
    assert row["code"] == receipt.code and row["tag"] == "v1" and "download only" in row["detail"]
    return receipt, calls, pauses


def test_k0_head_guard_and_explicit_override(tmp_path):
    size = 1_073_741_825
    receipt, calls, pauses = _mock_download(tmp_path, [_HTTPBody(**{"Content-Length": str(size)})])
    assert receipt.code == catalog.DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL
    assert calls == [("HEAD", None, 7)] and not pauses
    row = json.loads((tmp_path / "log.jsonl").read_text())
    assert row["url"] == "https://example.invalid/artifact.zip" and row["bytes"] == size
    assert not list(tmp_path.glob("artifact*"))
    unknown, calls, _ = _mock_download(tmp_path, [_HTTPBody(), _HTTPBody(b"abcdef")])
    assert unknown.code == catalog.AdmissionCode.FETCH_OK and len(calls) == 2
    ok, _, _ = _mock_download(tmp_path, [_HTTPBody(**{"Content-Length": "6"}), _HTTPBody(b"abcdef")],
                              max_local_bytes=5, allow_large_local=True)
    assert ok.code == catalog.AdmissionCode.FETCH_OK


def test_p2_04_oversized_head_removes_preexisting_partial_file(tmp_path):
    part = tmp_path / "artifact.zip.part"
    part.write_bytes(b"abc")
    receipt, calls, pauses = _mock_download(
        tmp_path, [_HTTPBody(**{"Content-Length": "6"})], max_local_bytes=5)
    assert receipt.code == catalog.DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL
    assert receipt.byte_count == 6 and calls == [("HEAD", None, 7)] and not pauses
    assert not part.exists() and not (tmp_path / "artifact.zip").exists()


def test_k0_resume_and_shared_retry_budget(tmp_path):
    responses = [
        TimeoutError(), _HTTPBody(**{"Content-Length": "6"}), _HTTPBody(b"abc"), TimeoutError(),
        _HTTPBody(b"def", status=206, **{"Content-Range": "bytes 3-5/6", "Content-Length": "3"}),
    ]
    receipt, calls, pauses = _mock_download(tmp_path, responses)
    assert receipt.code == catalog.AdmissionCode.FETCH_OK and receipt.byte_count == 6
    assert pauses == [1, 2, 4]
    assert calls == [("HEAD", None, 7)] * 2 + [("GET", None, 7)] + [("GET", "bytes=3-", 7)] * 2
    assert (tmp_path / "artifact.zip").read_bytes() == b"abcdef"
    assert not (tmp_path / "artifact.zip.part").exists()
    failed, calls, pauses = _mock_download(tmp_path, [TimeoutError()] * 4)
    assert failed.code == catalog.AdmissionCode.REJ_UNAVAILABLE
    assert len(calls) == 4 and pauses == [1, 2, 4]


def test_k0_invalid_range_refused_and_full_body_restarts(tmp_path):
    part = tmp_path / "artifact.zip.part"
    part.write_bytes(b"xyz")
    bad = _HTTPBody(b"def", status=206, **{"Content-Range": "bytes 2-4/6"})
    receipt, _, _ = _mock_download(tmp_path, [_HTTPBody(**{"Content-Length": "6"}), bad])
    assert receipt.code == catalog.AdmissionCode.REJ_UNAVAILABLE and part.read_bytes() == b"xyz"
    receipt, calls, _ = _mock_download(tmp_path, [_HTTPBody(**{"Content-Length": "6"}), _HTTPBody(b"abcdef")])
    assert calls[-1] == ("GET", "bytes=3-", 7) and receipt.code == catalog.AdmissionCode.FETCH_OK
    assert (tmp_path / "artifact.zip").read_bytes() == b"abcdef"


@pytest.mark.parametrize(("body", "code"), [(b"abcde!", "REJ_HASH_MISMATCH"), (b"abcdef!", "REJ_UNAVAILABLE")])
def test_k0_no_publication_on_invalid_payload(tmp_path, body, code):
    receipt, _, _ = _mock_download(tmp_path, [_HTTPBody(**{"Content-Length": "6"}), _HTTPBody(body)])
    assert receipt.code == code and not (tmp_path / "artifact.zip").exists()
    if code == "REJ_HASH_MISMATCH":
        assert receipt.sha256 == sha256(body).hexdigest()


def test_p1_05_https_redirects_preserve_head_and_get():
    redirect = admission._HeadRedirect()
    url = "https://example.invalid/source"
    new_url = "https://other.invalid/archive.zip"
    for method in ("GET", "HEAD"):
        request = admission.Request(url, method=method)
        follow = redirect.redirect_request(request, None, 302, "", {}, new_url)
        assert follow.full_url == new_url and follow.get_method() == method
        with pytest.raises(ValueError, match="HTTPS"):
            redirect.redirect_request(request, None, 302, "", {}, "http://example.invalid")


def test_p1_05_both_methods_follow_redirects_without_reading_redirect_bodies(tmp_path):
    class Redirect(_HTTPBody):
        def read(self, *args):
            raise AssertionError("unexpected redirect body read")

    heads = Redirect(status=302, Location="https://cdn.invalid/final")
    gets = Redirect(status=307, Location="/next")
    responses = iter((heads, _HTTPBody(), gets, _HTTPBody(b"abcdef")))
    requested = []

    def opener(request, *, timeout):
        requested.append((request.get_method(), request.full_url))
        return next(responses)

    original = "https://example.invalid/artifact"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "attempts.jsonl")
    receipt = admission.download(original, tmp_path / "archive", source="A", log=log, opener=opener)
    assert receipt.code == "FETCH_OK" and heads.closed and gets.closed
    assert requested == [("HEAD", original), ("HEAD", "https://cdn.invalid/final"),
                         ("GET", "https://cdn.invalid/final"), ("GET", "https://cdn.invalid/next")]
    assert admission._verified_fetch(log, original, receipt.sha256, 6, ())
    assert not admission._verified_fetch(log, "https://cdn.invalid/next", receipt.sha256, 6, ())


def test_p1_05_capture_and_bound_chunked_payload_without_content_length(tmp_path):
    class CountedBody(_HTTPBody):
        received = 0

        def read(self, count):
            chunk = super().read(min(count, 2))
            self.received += len(chunk)
            return chunk

    body = CountedBody(b"abcdefg" * 100)
    deferred, calls, _ = _mock_download(tmp_path, [_HTTPBody(), body], max_local_bytes=5)
    assert deferred.code == catalog.DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL
    assert body.received == deferred.byte_count == 6
    assert not list(tmp_path.glob("artifact*"))
    assert calls == [("HEAD", None, 7), ("GET", None, 7)]
    part = tmp_path / "artifact.zip.part"
    part.write_bytes(b"forged")
    captured, _, _ = _mock_download(tmp_path, [_HTTPBody(), _HTTPBody(b"abcdef")],
                                    max_local_bytes=6, expected_sha256=None)
    assert captured.code == "FETCH_OK" and captured.sha256 == sha256(b"abcdef").hexdigest()
    assert captured.url == "https://example.invalid/artifact.zip" and captured.byte_count == 6
    assert not part.exists() and (tmp_path / "artifact.zip").read_bytes() == b"abcdef"
    assert "ELIG_PASS" not in (tmp_path / "log.jsonl").read_text()
    for index in (0, 1):
        responses = [_HTTPBody(), _HTTPBody(b"abcdef")]
        responses[index].url = "http://example.invalid/redirect"
        bad, calls, _ = _mock_download(tmp_path, responses)
        assert bad.code == "REJ_UNAVAILABLE" and len(calls) == index + 1


def test_p2_03_diag_repeat_preserves_live_production_allocation():
    from hegel_dual.core.betting import _experiments
    from hegel_dual.controls.flat_exact import _ledgers


    d = _stage0_contract(str(uuid4()))
    production = TestAllocationRegistry(d.experiment_id)
    pair = PairedExecution(replace(_stage0_state(), allocation=production))
    production.allocate(d)
    first = production.observe(1, "a", 1)
    action = ActionTuple("ATTEMPT_CANDIDATE", "q")
    pair.commit(action, ObservationRecord(bet=first), "prefix", registry=production)
    initial = production.checkpoint()
    counts = len(_experiments), len(_ledgers)
    with pytest.raises(ValueError):
        suite.unregister_diagnostic_experiment(d.experiment_id)
    for _ in range(4):
        checks = suite.allocation_checks()
        assert set(checks) == {"T2-04A", "T2-04B"}
        assert all(r["passed"] and not r["evidence_writes"] for r in checks.values())
        assert (len(_experiments), len(_ledgers)) == counts
        assert suite._d02()["passed"]
        assert (len(_experiments), len(_ledgers)) == counts
        assert TestAllocationRegistry(d.experiment_id).authority is production
        assert production.checkpoint() == initial and production.current(1) is first
        assert pair.flat.allocation.alloc_admitted_tbl == {1: 1}
        with pytest.raises(ValueError):
            production.observe(1, "a", 0)
    next_bet = production.observe(1, "b", 1)
    assert pair.commit(action, ObservationRecord(bet=next_bet), "next",
                       registry=production).verdict == S.S_MINUS_STAT


@pytest.mark.parametrize(("n", "rounded", "power"), [(7, 207.47, 0), (11, 4374.47, 0), (12, 9373.86, 1)])
def test_constant_loss_crossing_power(n, rounded, power):
    result = admission.prospective_crossing_power(
        {Fraction(5, 14): 1}, n=n, p=Fraction(1, 10), stake=Fraction(40, 9), j=20)
    assert result.threshold == 8400
    assert result.terminal_wealth == Fraction(15, 7) ** n
    assert round(float(result.terminal_wealth), 2) == rounded
    assert result.power == result.lower_bound == power
    assert result.status == ("PASS" if power else "HOLD")


def test_prospective_budget_and_missingness_never_reset_alpha():
    law = {Fraction(5, 14): 1}
    calc = admission.prospective_crossing_power
    baseline = calc(law, j=20)
    assert baseline.status == "HOLD" and baseline.n == 7
    assert calc(law, j=20, n=12, budget=16) == baseline
    assert calc(law, j=20, budget=25).status == "PASS"
    assert calc(law, j=20, budget=25, unavailable=1).status == "HOLD"
    assert calc(law, j=20, budget=25, m_j=2).threshold == 16800
    assert calc(law, j=20, budget=25, m_j=2).status == "HOLD"
    with pytest.raises(ValueError):
        calc({1: Fraction(1, 2)})
    with pytest.raises(ValueError):
        calc({2: 1})


def test_exact_first_crossing_and_conservative_bound():
    calc = admission.prospective_crossing_power
    law = {0: Fraction(1, 2), 1: Fraction(1, 2)}
    assert calc(law, n=6).power == Fraction(26, 64)
    assert calc(law, n=7).power == Fraction(68, 128)
    assert calc(law, n=7, j=20).power == Fraction(8, 128)
    bound = calc(law, n=7, max_states=1)
    assert bound.power is None and 0 <= bound.lower_bound < calc(law, n=7).power
    # A conditional floor of 3/4 guarantees at least half the mass above 1/2.
    bound = calc(mean_lower_bound=Fraction(3, 4), cut=Fraction(1, 2))
    binary = calc({Fraction(1, 2): Fraction(1, 2), 0: Fraction(1, 2)})
    assert bound.power is None and bound.lower_bound == binary.power
    assert calc(mean_lower_bound=1, cut=Fraction(3, 4)).status == "PASS"


@pytest.mark.parametrize("z", [0.3999999999999, Decimal("0.3999999999999"), Fraction("0.3999999999999")])
def test_p0_07_exact_subthreshold_loss_matches_runtime(tmp_path, z):
    from hegel_dual.stage0.authority import INDEPENDENT_ENTROPY_COMMITTED, derive_committed_rng_tape

    p, wealth = Fraction(1, 100), Fraction("39.99999999999")
    power = admission.prospective_crossing_power(population={z: 1}, p=p, stake=100)
    assert power == admission.prospective_crossing_power({z: 1}, n=1, p=p, stake=100)
    assert power.n == 1 and power.terminal_wealth == wealth < power.threshold == 40
    assert power.power == 0 and power.status == "HOLD"
    context = (None, "generic_finite_population", 1, "fixed")
    commitment = admission.canonical_semantic_hash(("generic_finite_commitment", 1, "fixed", ("a",), "frozen"))
    plan = CoherentFinitePopulationDesign(
        ("a",), "frozen", null_p=p, committed_losses={"a": z},
        randomization_mode=INDEPENDENT_ENTROPY_COMMITTED,
        test_index=1, variant_id="fixed", schedule_purpose="generic_finite_population", tape_context=context,
        randomization_entropy_hex="cd"*32, commitment_digest=commitment,
        rng_tape=derive_committed_rng_tape(("a",), "frozen", commitment, "cd"*32, tape_context=context))
    d = replace(_stage0_contract("stage0:" + str(uuid4()), ("a",)), null_p=p, stake_rule=100)
    with _writer(d, tmp_path) as writer:
        writer.allocate(d, design=plan)
        event = writer.submit_statistical_observation(d, "a", z, predictor_digest="frozen")
        bet = event.observation.bet
        assert event.verdict == "UNKNOWN" and not bet.alarm_triggered
        assert bet.wealth == power.terminal_wealth and bet.history == ((100, wealth / 100),)
        assert writer.core_writes == writer.flat_writes == 0


def test_finite_population_recursion_matches_all_permutations():
    frequencies = {0: 2, Fraction(1, 3): 1, 1: 2}
    orders = set(permutations(Counter(frequencies).elements()))
    alarms = 0
    for order in orders:
        process = BettingProcess(Fraction(1, 10), Fraction(40, 9), archive_size=len(order))
        for z in order:
            process = process.observe(z)
        alarms += process.alarm_triggered
    calculated = admission.prospective_crossing_power(population=frequencies, n=4)
    assert calculated.n == 4
    # Test a full eligible census, including archive exhaustion.
    full = admission.prospective_crossing_power(population=frequencies)
    assert full.n == 5 and full.power == Fraction(alarms, len(orders))
    assert calculated.power <= full.power


def test_ordered_aliases_and_prospective_folds():
    resolve = admission.resolve_fields
    source = catalog.ARENA_A_PRIMARY[0]
    required = ("Module ID", "V", "I")
    assert resolve(source, (*required, "brand", "module Model", " MODEL "))["model"] == " MODEL "
    assert resolve(source, (*required, "brand", "module Model"))["model"] == "module Model"
    assert resolve(source, (*required, "brand"))["model"] == "brand"
    for extra in ((), ("Model", "model ")):
        with pytest.raises(ValueError):
            resolve(source, (*required, *extra))
    for spec in catalog.ARENA_A_SOURCES:
        headers = [aliases[0] for _, aliases in spec.field_aliases]
        assert tuple(resolve(spec, reversed(headers))) == tuple(dict(spec.field_aliases))
    with pytest.raises(ValueError):
        admission.assign_outer_folds(catalog.select_arena_a(lambda _: "REJ_LICENSE"))


def test_p2_02_outer_folds_require_authenticated_catalog_rosters(tmp_path):
    code = catalog.AdmissionCode.ELIG_PASS
    first, second, *_ = catalog.ARENA_B_CLASSES
    wrong_classes = (*first.candidates, second.candidates[0])
    foreign = replace(catalog.ARENA_A_PRIMARY[0], name="other")
    for rows in (wrong_classes, (foreign, *catalog.ARENA_A_PRIMARY[1:]),
                 (catalog.ARENA_A_PRIMARY[1], *catalog.ARENA_A_PRIMARY[1:])):
        with pytest.raises(ValueError):
            admission.assign_outer_folds(catalog.RosterDecision(code, rows, ()))
    for roster in (catalog.select_arena_a(lambda _: code),
                   catalog.select_arena_b(lambda *_: (code, ()))):
        with pytest.raises(ValueError, match="unverified"):
            admission.assign_outer_folds(roster)
        object.__setattr__(roster, "receipts", ((),) * len(roster.attempts))
        assert not roster.verified
    with pytest.raises(ValueError):
        catalog.select_arena_a(lambda _: catalog.AdmissionCode.FETCH_OK)
    real_a = catalog.select_arena_a(lambda s: _screen_rows(tmp_path, s, _arena_a_rows(s)))

    def screen(candidate, claimed):
        # Five independent synthetic source modules use the same infrastructure.
        archive = tmp_path / f"module-{candidate.class_rank}.zip"
        _, module = _upstream_examples()
        module = module.replace("Sample.p", f"F{candidate.class_rank}.p")
        digest = _synthetic_checkout(archive, module, candidate=candidate)
        return _verified_formal(candidate, archive, digest, catalog.AppendOnlyAdmissionLog(
            tmp_path / "formal.jsonl"), claimed=claimed)

    real_b = catalog.select_arena_b(screen)
    for roster in (real_a, real_b):
        assert roster.verified and len(roster.receipts) == len(roster.attempts)
        folds = admission.assign_outer_folds(roster)
        assert len(set(folds)) == len(roster.selected)
        assert folds == admission.assign_outer_folds(roster)
        with pytest.raises(ValueError):
            admission.assign_outer_folds(replace(roster, selected=roster.selected[::-1]))


def test_p2_02_all_reserve_roster_rejects_fabricated_or_incomplete_receipts(tmp_path):
    code = catalog.AdmissionCode
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "screening.jsonl")

    # Manually appended ELIG_PASS records without actual screening cannot verify a roster.
    def forged_screen(candidate, claimed):
        passed = candidate.rank == 4
        result = code.ELIG_PASS if passed else code.REJ_UNAVAILABLE
        row = log.append(candidate.module, "https://example.invalid/archive", "a" * 64 if passed else None,
                         42 if passed else None, result, tag=candidate.tag)
        return catalog._screened(candidate, (row,), code=result, family=catalog.FamilyLineage(candidate.module))

    forged = catalog.select_arena_b(forged_screen)
    assert len(forged.attempts) == 20 and not forged.verified
    with pytest.raises(ValueError, match="unverified"):
        admission.assign_outer_folds(forged)

    # Real screen_arena_b on five synthetic Mathlib reserves authenticates the roster.
    real_log = catalog.AppendOnlyAdmissionLog(tmp_path / "real_reserve.jsonl")
    rev = "a" * 40
    dep = tmp_path / "batteries_dep.zip"
    with zipfile.ZipFile(dep, "w") as release:
        release.writestr(f"batteries-{rev}/Batteries/Sample.lean", "import Init\n")
    dep_pin = sha256(dep.read_bytes()).hexdigest()

    def real_screen(candidate, claimed):
        if candidate.rank != 4:
            row = real_log.append(candidate.module, "https://example.invalid/primary", None, None,
                                  code.REJ_UNAVAILABLE, tag=candidate.tag)
            return catalog._screened(candidate, (row,), code=code.REJ_UNAVAILABLE)
        archive = tmp_path / f"reserve-{candidate.class_rank}.zip"
        _, module = _upstream_examples()
        module = module.replace("Sample.p", f"R{candidate.class_rank}.p")
        digest = _synthetic_checkout(archive, module, candidate=candidate,
                                     manifest={"packages": [{"name": "batteries", "rev": rev}]})
        return _verified_formal(candidate, archive, digest, real_log, claimed=claimed,
                                extra_package_archives={"batteries": (dep, dep_pin)})

    roster = catalog.select_arena_b(real_screen)
    assert len(roster.attempts) == 20 and roster.verified and len(admission.assign_outer_folds(roster)) == 5
    assert all(c.rank == 4 for c in roster.selected)
    assert all(r.code == code.ELIG_PASS for group in roster.receipts for r in group)
    (first,), *remaining = roster.receipts
    empty = real_log.append(first.source, first.url, first.sha256, 0, code.ELIG_PASS, tag=first.tag)
    wrong = real_log.append("Other.Module", first.url, first.sha256, 1, code.ELIG_PASS, tag=first.tag)
    fetched = real_log.append(first.source, first.url, first.sha256, 1, code.FETCH_OK, tag=first.tag)
    manual = real_log.append(first.source, first.url, first.sha256, first.bytes, code.ELIG_PASS, tag=first.tag)
    for bad in (None, replace(first, sha256=None, bytes=None), replace(first, sha256="x" * 64),
                replace(first, bytes=True), replace(first, bytes=[]), empty, wrong, fetched, manual):
        object.__setattr__(roster, "receipts", ((bad,), *remaining))
        assert not roster.verified
        with pytest.raises(ValueError, match="unverified"):
            admission.assign_outer_folds(roster)


def test_offline_arena_a_independent_hash_replay_and_group_support(tmp_path):
    code = catalog.AdmissionCode
    source = catalog.ARENA_A_PRIMARY[4]
    archive = tmp_path / "drift.zip"
    payload = b"synthetic raw component"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        output.writestr("batch.dat", payload)
    url = "https://example.invalid/drift.zip"
    files = {url: archive}
    rows = tuple(admission.ParsedRow({"Batch": i, "S1_f1": "1.25"}, str(i), f"id{i}", i >= 7)
                 for i in range(1, 11))
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "attempts.jsonl")
    frozen = admission.asset_hashes(files, {"measurements": rows})
    assert frozen.raw == ((url, sha256(archive.read_bytes()).hexdigest()),)
    assert frozen.members == ((url, "batch.dat", sha256(payload).hexdigest()),)

    def screen(data=rows, *, license_id=source.license, measured=True, expected=None):
        parsed = {"measurements": data}
        pinned = expected or admission.asset_hashes(files, parsed)
        result = admission.screen_arena_a(
            source, files, license_id=license_id, measured=measured, expected=pinned,
            parse=lambda _: parsed, log=log)
        last = json.loads(log.path.read_text().splitlines()[-1])
        assert (last["url"], last["code"]) == (url, result.code)
        return result

    # P1-06. Self-hashing, an unrelated fetch, and a wrong digest cannot admit this asset.
    assert screen().code == code.REJ_HASH_MISMATCH
    digest, size = frozen.raw[0][1], archive.stat().st_size
    log.append(source.name, url + ".other", digest, size, code.FETCH_OK)
    log.append(source.name, url, "0" * 64, size, code.FETCH_OK)
    assert screen().code == code.REJ_HASH_MISMATCH
    log.append(source.name, url, digest, size, code.FETCH_OK, tag=source.version)
    panel = screen(expected=frozen)
    assert panel.code == code.ELIG_PASS
    assert set(dict(panel.bundles)) == {r.group_id for r in rows}
    assert set(dict(panel.bundles).values()) == {"Cal", "D1", "D2", "Eval"}
    assert screen(rows[::-1]).bundles == panel.bundles
    changed = (replace(rows[0], fields={"S1_f1": 900, "Batch": 1}), *rows[1:])
    assert screen(changed).bundles == panel.bundles
    assert screen(changed, expected=frozen).code == code.REJ_HASH_MISMATCH
    for layer in ("raw", "members", "tables"):
        assert screen(expected=replace(frozen, **{layer: ()})).code == code.REJ_HASH_MISMATCH
    assert screen(license_id="unknown").code == code.REJ_LICENSE
    assert screen(measured=False).code == code.REJ_NON_MEASURED
    assert screen([replace(r, fields={"Batch": 1}) for r in rows]).code == code.REJ_SCHEMA_MISSING
    assert screen([replace(r, challenge=False) for r in rows]).code == code.REJ_EMPTY_REGION
    assert screen([replace(rows[0], challenge=True), *rows[1:]]).code == code.REJ_SCHEMA_MISSING
    assert screen([replace(r, unit_id="same") for r in rows]).code == code.REJ_DEPENDENCY_OVERLAP
    assert screen([replace(r, available=i < 7) for i, r in enumerate(rows)]).code == code.REJ_INSUFFICIENT_GROUPS
    eligible = screen([replace(r, available=i < 8) for i, r in enumerate(rows)])
    assert eligible.code == code.ELIG_PASS and set(dict(eligible.bundles)) == set("12345678")

    # P0-06. Numeric aliases of both the group and the underlying physical unit.
    aliases = ("1", "01", "1.0", " 1 ", "+1", "1e0", "1.", ".1e1")
    assert screen([replace(r, group_id=a, fields={"Batch": 1, "S1_f1": 2})
                   for r, a in zip(rows, aliases)]).code == code.REJ_INSUFFICIENT_GROUPS
    assert screen([replace(r, unit_id=a) for r, a in zip(rows, aliases)]).code == code.REJ_DEPENDENCY_OVERLAP
    assert screen([replace(r, group_id=" 0" + r.group_id + ".00 ") for r in rows]).bundles == panel.bundles
    with pytest.raises(ValueError):
        admission.assign_bundles("5", aliases)
    for bad in (None, "", " ", "opaque", "NaN", "Inf", "-Infinity", float("nan"), float("inf")):
        invalid = replace(rows[0], fields={"Batch": 1, "S1_f1": bad})
        assert screen((invalid, *rows[1:])).code == code.REJ_SCHEMA_MISSING
    assert screen((replace(rows[0], available=False, fields={"Batch": 1, "S1_f1": float("nan")}),
                   *rows[1:])).code == code.ELIG_PASS


def _screen_rows(tmp_path, source, rows):
    url = f"https://example.invalid/{source.rank}"
    path = tmp_path / f"raw-{source.rank}.csv"
    path.write_bytes(b"synthetic")
    assets, tables = {url: path}, {"measurements": rows}
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "admission.jsonl")
    log.append(source.name, url, sha256(path.read_bytes()).hexdigest(), path.stat().st_size,
               catalog.AdmissionCode.FETCH_OK, tag=source.version)
    return admission.screen_arena_a(
        source, assets, license_id=source.license, measured=True, parse=lambda _: tables,
        expected=admission.asset_hashes(assets, tables), log=log)


def _arena_a_rows(source):
    """Synthetic joined measurements with at least eight independent parents."""
    if source.rank == "7":
        return [admission.ParsedRow(
            {"Station": f"S{i:02}", "Year": year, "Month": 1 if i % 2 else 5,
             "Day": 1, "Hour": 0, "PM2.5": 15},
            f"cluster-{i // 4}-{year}", f"unit-{i}-{year}", bool(i % 2))
            for year in range(2010, 2014) for i in range(12)]
    result = []
    for i in range(1, 9):
        values = {role: i for role, _ in source.field_aliases}
        values.update(age_days=i * 7, cooler=100, valve=100, pump_leak=0, accumulator=125 + i,
                      pctid=60 + i * 3, year=2000 + i, month=i, date=f"200{i}-{i:02d}-01",
                      timestamp=f"200{i}-{i:02d}-01 00:00:00", floor=i, rssi=-60)
        fields = {aliases[0]: values[role] for role, aliases in source.field_aliases}
        challenge = {"4": i < 5, "5": i >= 7, "8": i <= 3,
                     "R1": i in (1, 2, 6, 7, 8), "R2": i >= 3}.get(source.rank, i > 4)
        result.append(admission.ParsedRow(fields, str(i), f"id{i}", challenge))
    return result


@pytest.mark.parametrize("source", catalog.ARENA_A_SOURCES, ids=lambda s: s.rank)
def test_p0_06_primary_responses_and_source_grouping(tmp_path, source):
    code = catalog.AdmissionCode
    rows = _arena_a_rows(source)
    assert _screen_rows(tmp_path, source, rows).code == code.ELIG_PASS
    fields = rows[0].fields
    response = source.field_aliases[-1][1][0]
    bad = replace(rows[0], fields={**fields, response: "opaque"})
    assert _screen_rows(tmp_path, source, [bad, *rows[1:]]).code == code.REJ_SCHEMA_MISSING
    # Spoof eight groups while copying one source entity's fields.
    duplicated = [replace(row, fields=fields) for row in rows]
    assert _screen_rows(tmp_path, source, duplicated).code in (
        code.REJ_INSUFFICIENT_GROUPS, code.REJ_DEPENDENCY_OVERLAP)


def test_p0_06_hold_out_conditions_and_keep_cells_together(tmp_path):
    source = catalog.ARENA_A_PRIMARY[1]
    code = catalog.AdmissionCode
    rows = [admission.ParsedRow(
        {"Condition_ID": f"0{i}" if j else i, "Cell_ID": f"{i}-{j}", "Cycle": j, "Q_Rem": 3},
        f"condition-{i}-cell-{j}", f"unit-{i}-{j}", bool(j))
        for i in range(1, 9) for j in range(2)]
    assert _screen_rows(tmp_path, source, rows[:8]).code == code.REJ_INSUFFICIENT_GROUPS
    result = _screen_rows(tmp_path, source, rows)
    assert result.code == code.ELIG_PASS
    splits = dict(result.bundles)
    assert all(splits[a.group_id] == splits[b.group_id] for a, b in zip(rows[::2], rows[1::2]))
    forged = [replace(r, parent_group_id=r.group_id) for r in rows]
    assert _screen_rows(tmp_path, source, forged).code == code.REJ_DEPENDENCY_OVERLAP
    rows[-1] = replace(rows[-1], fields={**rows[-1].fields, "Cell_ID": "1-0"})
    assert _screen_rows(tmp_path, source, rows).code == code.REJ_DEPENDENCY_OVERLAP


@pytest.mark.parametrize("rank", ["1", "2"], ids=["Sandia", "UConn"])
def test_p0_06_recompute_cal_median_and_reject_fabricated_flags(tmp_path, rank):
    source = catalog.ARENA_A_PRIMARY[int(rank) - 1]
    code = catalog.AdmissionCode
    rows = _arena_a_rows(source)
    if rank == "1":
        # Cal module maxima are 4 and 8. Repeated low readings cannot lower the knee.
        rows.extend(replace(rows[7], fields={**rows[7].fields, "V": v}, challenge=False)
                    for v in (1, 2, 3))
        field, boundary = "V", "4.5"
    else:
        # Cal cycles are 2 and 6. Repeated Eval measurements cannot shift their median.
        rows.extend(replace(rows[0], fields={**rows[0].fields, "cycle_index": i}, challenge=True)
                    for i in range(20, 30))
        field, boundary = "cycle_index", "4.0"
    edge = replace(rows[0], fields={**rows[0].fields, field: boundary})
    above = replace(edge, fields={**edge.fields, field: boundary + "00000000000000000000000000001"},
                    challenge=True)
    assert _screen_rows(tmp_path, source, [*rows, edge, above]).code == code.ELIG_PASS
    for forged in (replace(edge, challenge=True), replace(above, challenge=False)):
        assert _screen_rows(tmp_path, source, [*rows, forged]).code == code.REJ_SCHEMA_MISSING
    fabricated = [replace(r, challenge=False) for r in rows]
    assert _screen_rows(tmp_path, source, fabricated).code == code.REJ_SCHEMA_MISSING


def test_p0_06_concrete_near_identical_recipes_cannot_cross_groups(tmp_path):
    source = catalog.ARENA_A_PRIMARY[2]
    code = catalog.AdmissionCode
    rows = _arena_a_rows(source)
    fields = {**rows[0].fields, "Age_days": 56}
    ingredients = [aliases[0] for _, aliases in source.field_aliases[:7]]
    fields.update(dict.fromkeys(ingredients, "1.000001"))
    adjacent = replace(rows[1], fields=fields, unit_id="new", challenge=True)
    assert _screen_rows(tmp_path, source, [*rows, adjacent]).code == code.REJ_DEPENDENCY_OVERLAP
    merged = replace(adjacent, group_id=rows[0].group_id)
    assert _screen_rows(tmp_path, source, [*rows, merged]).code == code.ELIG_PASS
    bridge = replace(adjacent, fields={**fields, "Cement": "1.000002"}, unit_id="next")
    assert _screen_rows(tmp_path, source, [*rows, merged, bridge]).code == code.REJ_DEPENDENCY_OVERLAP
    outside = replace(adjacent, fields={**fields, "Cement": "1.00000100000000000000000000000000001"})
    assert _screen_rows(tmp_path, source, [*rows, outside]).code == code.ELIG_PASS
    assert _screen_rows(tmp_path, source, [*rows, replace(adjacent, available=False)]).code == code.ELIG_PASS


def test_p0_06_beijing_four_station_clusters_cannot_cross_splits(tmp_path):
    source = catalog.ARENA_A_PRIMARY[6]
    code = catalog.AdmissionCode
    rows = _arena_a_rows(source)
    named = [replace(r, fields={**r.fields, "Station Cluster": i % 12 // 4})
             for i, r in enumerate(rows)]
    result = _screen_rows(tmp_path, source, named)
    assert result.code == code.ELIG_PASS
    stable = [replace(r, parent_group_id=str(r.fields["Station Cluster"])) for r in named]
    assert _screen_rows(tmp_path, source, stable).bundles == result.bundles
    inconsistent = [replace(stable[0], parent_group_id="wrong"), *stable[1:]]
    assert _screen_rows(tmp_path, source, inconsistent).code == code.REJ_DEPENDENCY_OVERLAP
    # Assign a Cal station to a group from the Eval year of the same cluster.
    crossing = replace(rows[0], group_id=rows[36].group_id)
    assert _screen_rows(tmp_path, source, [crossing, *rows[1:]]).code == code.REJ_DEPENDENCY_OVERLAP
    bad = replace(named[0], fields={**named[0].fields, "Station Cluster": 1})
    assert _screen_rows(tmp_path, source, [bad, *named[1:]]).code == code.REJ_DEPENDENCY_OVERLAP
    assert _screen_rows(tmp_path, source, rows[:36]).code == code.REJ_INSUFFICIENT_GROUPS


@pytest.mark.parametrize("rank", ["5", "7", "8", "R1"])
def test_p0_06_forward_time_splits_derive_periods_from_source_fields(tmp_path, rank):
    source = next(s for s in catalog.ARENA_A_SOURCES if s.rank == rank)
    rows = []
    for i in range(8):
        year, month = 2010 + i // 2, 1 if i % 2 else 5
        fields = {
            "5": {"Batch": i + 1, "S1_f1": "5e-3"},
            "7": {"Station": i, "Year": year, "Month": month, "Day": 1, "Hour": 0, "PM2.5": 15},
            # October and February of the following calendar year share one water year.
            "8": {"Gauge_ID": i, "Drainage_Region": i, "Discharge_Spec": 1,
                  "Date": f"{year + 1}-02-01" if i % 2 else f"{year}-10-01"},
            "R1": {"Client": i, "Load": 2,
                   "Timestamp": f"2025-{1 + 3 * (i // 2) + 2 * (i % 2):02d}-01 02:00:00"},
        }[rank]
        challenge = {"5": i >= 6, "7": i % 2 == 1, "8": i % 2 == 1, "R1": i in (0, 3, 4, 7)}[rank]
        rows.append(admission.ParsedRow(fields, str(8 - i), str(i), challenge))
    if rank == "7":
        assert _screen_rows(tmp_path, source, rows).code == catalog.AdmissionCode.REJ_INSUFFICIENT_GROUPS
        rows = _arena_a_rows(source)
        result = _screen_rows(tmp_path, source, rows[::-1])
        assert result.code == catalog.AdmissionCode.ELIG_PASS and len(result.bundles) == 12
        splits = dict(result.bundles)
        for row in rows:
            assert splits[row.group_id] == ("Cal", "D1", "D2", "Eval")[row.fields["Year"] - 2010]
        return
    result = _screen_rows(tmp_path, source, rows[::-1])
    assert result.code == catalog.AdmissionCode.ELIG_PASS
    splits = dict(result.bundles)
    assert [splits[row.group_id] for row in rows] == ["Cal", "Cal", "D1", "D1", "D2", "D2", "Eval", "Eval"]
    if rank == "R1":
        clustered = [replace(r, fields={**r.fields, "Client_Cluster": i // 2}) for i, r in enumerate(rows)]
        assert _screen_rows(tmp_path, source, clustered).code == catalog.AdmissionCode.REJ_INSUFFICIENT_GROUPS
    # An additional row from the first entity spans every split boundary.
    if rank != "5":
        key = {"8": "Drainage_Region", "R1": "Client"}[rank]
        spanning = replace(rows[-1], fields={**rows[-1].fields, key: 0}, group_id="9", unit_id="9")
        invalid = _screen_rows(tmp_path, source, rows + [spanning])
        assert invalid.code == catalog.AdmissionCode.REJ_DEPENDENCY_OVERLAP


def _synthetic_checkout(path, module, *, toolchain="v4.35.0", license_text=None,
                        candidate=catalog.ARENA_B_CLASSES[0].candidates[0], manifest=None):
    package = candidate.repository.split("/")[-1]
    root = package + "-4.35.0/"
    with zipfile.ZipFile(path, "w") as release:
        release.writestr(root + "LICENSE", license_text or "Apache License Version 2.0, January 2004")
        release.writestr(root + "lean-toolchain", "leanprover/lean4:" + toolchain)
        if package == "batteries":
            release.writestr(root + "Batteries/Sample.lean", "import Init\n")
            release.writestr(root + "Batteries/Tactic/Helper.lean", "import Init\n")
        if manifest is not None:
            release.writestr(root + "lake-manifest.json", json.dumps(manifest))
        release.writestr(root + candidate.module.replace(".", "/") + ".lean", module)
    return sha256(path.read_bytes()).hexdigest()


def _upstream_examples(n=16):
    goals = {f"Sample.p{i}": f"∀ n : Nat, n ≤ n + {i}" for i in range(2, n + 2)}
    module = "import Batteries.Sample\n" + "".join(
        f"theorem {name} : {q} := fun n => Nat.le_add_right n _\n" for name, q in goals.items())
    return goals, module


def _verified_formal(candidate, archive, digest, log, **kwargs):
    url = f"https://github.com/{candidate.repository}/archive/refs/tags/{candidate.tag}.zip"
    log.append(candidate.module, url, sha256(archive.read_bytes()).hexdigest(), archive.stat().st_size,
               catalog.AdmissionCode.FETCH_OK, tag=candidate.tag)
    return admission.screen_arena_b(candidate, archive, log=log, expected_sha256=digest, **kwargs)


def test_offline_batteries_checkout_kernel_receipts_and_lineage(tmp_path):
    code = catalog.AdmissionCode
    candidate = catalog.ARENA_B_CLASSES[0].candidates[0]
    archive = tmp_path / "synthetic.zip"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl")
    challenges, module = _upstream_examples()
    digest = _synthetic_checkout(archive, module)

    def screen(goals=challenges, expected=digest, claimed=(), **kwargs):
        return _verified_formal(candidate, archive, expected, log, challenges=goals, claimed=claimed, **kwargs)

    result = screen(dict(reversed(tuple(challenges.items()))))
    assert result.code == code.ELIG_PASS, log.path.read_text()
    assert result.lineage == (candidate.module, "Batteries.Sample")
    assert result.module_imports == {"Batteries.Sample"} and result.selected_decls == challenges.keys()
    assert "Nat.le_add_right" in result.transitive_used_consts
    assert tuple(dict(result.challenge_receipts)) == tuple(challenges)
    assert len(set(dict(result.challenge_receipts).values())) == 16
    assert all(len(digest) == 64 for _, digest in result.challenge_receipts)
    assert Counter(dict(result.bundles).values()) == {"Cal": 2, "D1": 4, "D2": 4, "Eval": 4, "Regression": 2}
    assert screen(claimed={"Batteries.Sample"}).code == code.REJ_DEPENDENCY_OVERLAP
    assert screen({**challenges, "Sample.p2": "True"}).code == code.REJ_CHALLENGE_TYPE_MISMATCH
    assert screen(dict(list(challenges.items())[:15])).code == code.REJ_INSUFFICIENT_GROUPS
    assert screen(expected="0" * 64).code == code.REJ_HASH_MISMATCH
    bad = _synthetic_checkout(archive, module, toolchain="v4.36.0")
    assert screen(expected=bad).code == code.REJ_ELAB_FAIL
    unknown = _synthetic_checkout(archive, module, license_text="unknown")
    assert screen(expected=unknown).code == code.REJ_LICENSE
    dependent = module.replace("n ≤ n + 3 := fun n => Nat.le_add_right n _",
                               "n ≤ n + 3 := fun n => Nat.le_trans (Sample.p2 n) (Nat.le_succ _)")
    assert screen(expected=_synthetic_checkout(archive, dependent)).code == code.REJ_DEPENDENCY_OVERLAP
    _synthetic_checkout(archive, module)
    with zipfile.ZipFile(archive, "a") as release:
        release.writestr("batteries-4.35.0/Batteries/Leak.lean", "import Batteries.Data.Vector.Lemmas\n")
    root = tmp_path / "leak-check"
    assert admission._checkout(candidate, archive, root) is None
    leaked, family, ordered = admission._audit_lean(candidate, root, challenges, ("Init", "Batteries.Leak"))
    assert leaked == code.REJ_DEPENDENCY_OVERLAP and not family and not ordered
    collision = module + "theorem Sample.alias : ∀ n : Nat, min n 0 = 0 := Nat.min_zero\n"
    assert screen({**challenges, "Sample.alias": "∀ n : Nat, min n 0 = 0"},
                  _synthetic_checkout(archive, collision)).code == code.REJ_DEPENDENCY_OVERLAP
    first = json.loads(log.path.read_text().splitlines()[0])
    assert first["tag"] == "v4.35.0" and first["sha256"] == digest
    assert first["url"] == "https://github.com/leanprover-community/batteries/archive/refs/tags/v4.35.0.zip"


def test_p0_05_full_inventory_transitive_alias_and_background_quarantine(tmp_path):
    targets = admission._exposed_m0_targets()
    assert len(targets) == 40 and {"Nat.max_zero", "Char.toNat_val"} <= targets
    candidate = catalog.ARENA_B_CLASSES[0].candidates[0]
    archive = tmp_path / "synthetic.zip"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl")
    goals, module = _upstream_examples()
    # Local.add is an ordinary definition of the exposed Nat.zero_max type.
    # Sample.transitive references only a wrapper, never the exposed name.
    module += """
theorem Sample.max : ∀ n : Nat, max n 0 = n := Nat.max_zero
theorem Sample.solved : ∀ n : Nat, n ≤ n := Nat.le_refl
def Local.add : ∀ n : Nat, n + 0 = n := fun _ => rfl
def Local.wrapper (n : Nat) : n ≤ n + 100 := by
  have h := Local.add n
  exact Nat.le_trans (Nat.le_of_eq h.symm) (Nat.le_add_right n _)
theorem Sample.transitive : ∀ n : Nat, n ≤ n + 101 :=
  fun n => Nat.le_trans (Local.wrapper n) (Nat.le_succ _)
theorem Sample.direct : ∀ n : Nat, n ≤ n + 102 :=
  fun n => Nat.le_trans (Nat.le_of_eq (Nat.zero_max n).symm) (Nat.le_add_right n _)
theorem Sample.duplicate : ∀ n : Nat, n ≤ n + 2 := fun n => Nat.le_add_right n _
theorem Sample.depends : ∀ n : Nat, n ≤ n + 18 :=
  fun n => Nat.le_trans (Sample.p17 n) (Nat.le_succ _)
axiom foreignAxiom : ∀ n : Nat, n ≤ n + 200
theorem Sample.unclean : ∀ n : Nat, n ≤ n + 200 := foreignAxiom
"""
    digest = _synthetic_checkout(archive, module)
    auto = _verified_formal(candidate, archive, digest, log)
    assert auto.code == catalog.AdmissionCode.ELIG_PASS, log.path.read_text()
    assert tuple(dict(auto.challenge_receipts)) == tuple(goals)
    assert "Local.add" not in auto.transitive_used_consts
    for name, proposition in (("max", "max n 0 = n"), ("solved", "n ≤ n"), ("transitive", "n ≤ n + 101")):
        supplied = {**goals, f"Sample.{name}": f"∀ n : Nat, {proposition}"}
        denied = _verified_formal(candidate, archive, digest, log, challenges=supplied)
        assert denied.code == catalog.AdmissionCode.REJ_DEPENDENCY_OVERLAP


def test_p0_05_quarantine_ignores_proof_only_universe_parameters(tmp_path):
    candidate = catalog.ARENA_B_CLASSES[0].candidates[0]
    archive = tmp_path / "redundant-universes.zip"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl")
    goals, module = _upstream_examples(15)
    goals["Sample.generic"] = "∀ (_ : Type v) (_ : Type u) (n : Nat), n ≤ n + 50"
    # Synchronous elaboration keeps u in the declaration's universe list
    # when it appears only in the proof. The generic control uses two real
    # universes, declared in reverse order in its duplicate.
    module += """
set_option Elab.async false
theorem Sample.generic.{u, v, w} : ∀ (_ : Type v) (_ : Type w) (n : Nat), n ≤ n + 50 :=
  let _ghost := Type u
  fun _ _ n => Nat.le_add_right n _
theorem Sample.max.{u} : ∀ n : Nat, max n 0 = n := by
  let _ghost := Type u
  intro n
  cases n <;> rfl
theorem Sample.solved.{u} : ∀ n : Nat, n ≤ n :=
  let _ghost := Type u
  fun _ => Nat.le.refl
def Local.add.{u} : ∀ n : Nat, n + 0 = n :=
  let _ghost := Type u
  fun _ => rfl
def Local.wrapper (n : Nat) : n ≤ n + 100 :=
  Nat.le_trans (Nat.le_of_eq (Local.add.{0} n).symm) (Nat.le_add_right n _)
theorem Sample.transitive : ∀ n : Nat, n ≤ n + 101 :=
  fun n => Nat.le_trans (Local.wrapper n) (Nat.le_succ _)
theorem Sample.duplicate.{w, v} : ∀ (_ : Type v) (_ : Type w) (n : Nat), n ≤ n + 50 :=
  fun _ _ n => Nat.le_add_right n _
theorem Sample.ghostMax.{u} : (let _ghost := Type u; ∀ n : Nat, Max.max n 0 = n) := Nat.max_zero
theorem Sample.ghostSolved.{u} : (let _ghost := Type u; ∀ n : Nat, n ≤ n) := fun _ => Nat.le.refl
def Local.ghostAdd.{u} : (let _ghost := Type u; ∀ n : Nat, n + 0 = n) := fun _ => rfl
def Local.ghostWrap (n : Nat) : n ≤ n + 105 :=
  Nat.le_trans (Nat.le_of_eq (Local.ghostAdd.{0} n).symm) (Nat.le_add_right n _)
theorem Sample.ghostTransitive : ∀ n : Nat, n ≤ n + 106 :=
  fun n => Nat.le_trans (Local.ghostWrap n) (Nat.le_succ _)
"""
    digest = _synthetic_checkout(archive, module)
    auto = _verified_formal(candidate, archive, digest, log)
    assert auto.code == catalog.AdmissionCode.ELIG_PASS, log.path.read_text()
    assert auto.selected_decls == goals.keys()
    for name, proposition in (
        ("max", "∀ n : Nat, max n 0 = n"), ("solved", "∀ n : Nat, n ≤ n"),
        ("transitive", "∀ n : Nat, n ≤ n + 101"), ("duplicate", goals["Sample.generic"]),
        ("ghostMax", "∀ n : Nat, max n 0 = n"), ("ghostSolved", "∀ n : Nat, n ≤ n"),
        ("ghostTransitive", "∀ n : Nat, n ≤ n + 106"),
    ):
        supplied = {**goals, f"Sample.{name}": proposition}
        denied = _verified_formal(candidate, archive, digest, log, challenges=supplied)
        assert denied.code == catalog.AdmissionCode.REJ_DEPENDENCY_OVERLAP, name
        assert not denied.challenge_receipts


def test_p1_03_compiled_imports_exclude_challenge_background(tmp_path):
    candidate = catalog.ARENA_B_CLASSES[0].candidates[0]
    archive = tmp_path / "synthetic.zip"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl")
    _, module = _upstream_examples()
    digest = _synthetic_checkout(archive, module)
    prior = catalog.FamilyLineage("Batteries.Data.List.Lemmas", frozenset({"Batteries.Tactic.Helper"}))
    root = tmp_path / "import-check"
    assert admission._checkout(candidate, archive, root) is None
    code, lineage, _ = admission._audit_lean(candidate, root, {}, ("Init", "Batteries.Tactic.Helper"))
    assert code == catalog.AdmissionCode.ELIG_PASS and lineage.module_imports == {"Batteries.Sample"}
    result = _verified_formal(candidate, archive, digest, log, claimed=(prior,))
    assert result.code == catalog.AdmissionCode.ELIG_PASS
    assert result.module_imports == {"Batteries.Sample"}
    with pytest.raises(ValueError, match="original lineage"):
        catalog.select_arena_b(lambda *_: (result, ()))
    with_dependency = replace(prior, selected_decls=frozenset({"Nat.le_add_right"}))
    result = _verified_formal(candidate, archive, digest, log, claimed=(with_dependency,))
    assert result.code == catalog.AdmissionCode.REJ_DEPENDENCY_OVERLAP


def test_p1_04_manifestless_mathlib_cannot_admit_even_with_complete_imports(tmp_path):
    candidate = catalog.ARENA_B_CLASSES[0].candidates[3]
    archive = tmp_path / "manifestless.zip"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl")
    _, module = _upstream_examples(17)
    digest = _synthetic_checkout(archive, module, candidate=candidate)
    dependency = tmp_path / "batteries.zip"
    with zipfile.ZipFile(dependency, "w") as release:
        release.writestr("batteries-unpinned/Batteries/Sample.lean", "import Init\n")
    packages = {"batteries": (dependency, sha256(dependency.read_bytes()).hexdigest())}
    result = _verified_formal(candidate, archive, digest, log, extra_package_archives=packages)
    assert result.code == catalog.AdmissionCode.REJ_UNAVAILABLE and not result.challenge_receipts


def test_p1_04_mathlib_must_stage_verified_manifest_packages(tmp_path):
    candidate = catalog.ARENA_B_CLASSES[0].candidates[3]
    archive = tmp_path / "reserve.zip"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl")
    _, module = _upstream_examples()
    # Even a missing transitive import in a source-only fixture is an
    # acquisition problem. No elaboration failure is charged to the reserve.
    code = catalog.AdmissionCode
    incomplete = _synthetic_checkout(archive, module, candidate=candidate)
    assert _verified_formal(candidate, archive, incomplete, log).code == code.REJ_UNAVAILABLE
    rev = "a" * 40
    manifest = {"packages": [{"name": "batteries", "rev": rev}]}
    digest = _synthetic_checkout(archive, module, candidate=candidate, manifest=manifest)
    assert _verified_formal(candidate, archive, digest, log).code == code.REJ_UNAVAILABLE
    dependency = tmp_path / "batteries.zip"
    with zipfile.ZipFile(dependency, "w") as release:
        release.writestr(f"batteries-{rev}/Batteries/Sample.lean", "import Init\n")

    def screen(pin):
        return _verified_formal(candidate, archive, digest, log,
                                extra_package_archives={"batteries": (dependency, pin)})

    assert screen("0" * 64).code == code.REJ_HASH_MISMATCH
    pin = sha256(dependency.read_bytes()).hexdigest()
    result = screen(pin)
    assert result.code == code.ELIG_PASS, log.path.read_text()
    assert result.module_imports == {"Batteries.Sample"}
    assert pin in log.path.read_text()
    manifest["packages"][0]["rev"] = "b" * 40
    digest = _synthetic_checkout(archive, module, candidate=candidate, manifest=manifest)
    assert screen(pin).code == code.REJ_HASH_MISMATCH


def test_p1_06_only_issued_or_durable_matching_fetch_receipts(tmp_path):
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "empty.jsonl")
    result, _, _ = _mock_download(tmp_path, [_HTTPBody(), _HTTPBody(b"abcdef")])
    url, digest = result.url, result.sha256
    other = catalog.AppendOnlyAdmissionLog(tmp_path / "other.jsonl")
    record = other.append("A", url, digest, 6, catalog.AdmissionCode.FETCH_OK)
    for receipt in (result, record, (result,), {url: record}):
        assert admission._verified_fetch(log, url, digest, 6, receipt)
        assert not admission._verified_fetch(log, url, digest, 5, receipt)
        assert not admission._verified_fetch(log, url + "/other", digest, 6, receipt)
        assert not admission._verified_fetch(log, url, "0" * 64, 6, receipt)
    for forged in ({url: digest}, replace(record), replace(result),
                   other.append("A", url, digest, 6, catalog.AdmissionCode.ELIG_PASS)):
        assert not admission._verified_fetch(log, url, digest, 6, forged)


def test_p1_06_receipt_issuance_cannot_be_copied_or_rebound(tmp_path):
    import weakref

    log = catalog.AppendOnlyAdmissionLog(tmp_path / "empty.jsonl")
    other = catalog.AppendOnlyAdmissionLog(tmp_path / "original.jsonl")
    url, digest = "https://example.invalid/issued", "a" * 64
    issued = other.append("A", url, digest, 6, catalog.AdmissionCode.FETCH_OK)
    assert admission._verified_fetch(log, url, digest, 6, issued)
    clone = replace(issued)
    assert clone == issued and not clone.logged
    object.__setattr__(issued, "sha256", "b" * 64)
    assert not admission._verified_fetch(log, url, "b" * 64, 6, issued)
    assert admission._verified_fetch(other, url, digest, 6, ())
    ref = weakref.ref(issued)
    del issued
    assert ref() is None


def test_p1_06_raw_digest_and_caller_selected_background_rejected(tmp_path):
    candidate = catalog.ARENA_B_CLASSES[0].candidates[0]
    archive = tmp_path / "synthetic.zip"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl")
    _, module = _upstream_examples(17)
    digest = _synthetic_checkout(archive, module)
    url = f"https://github.com/{candidate.repository}/archive/refs/tags/{candidate.tag}.zip"
    denied = admission.screen_arena_b(candidate, archive, expected_sha256=digest, log=log,
                                       verified_receipts={url: digest})
    assert denied.code == catalog.AdmissionCode.REJ_HASH_MISMATCH and not denied.challenge_receipts
    log.append(candidate.module, url, digest, archive.stat().st_size, catalog.AdmissionCode.FETCH_OK)
    for background in ((), ("Std",), ("Init", "Batteries.Sample"), ("Init", "Init"), ["Init"]):
        with pytest.raises(ValueError, match="background"):
            admission.screen_arena_b(candidate, archive, expected_sha256=digest, log=log,
                                     background=background)


def test_p1_06_no_self_hash_caller_subset_or_reordering(tmp_path):
    candidate = catalog.ARENA_B_CLASSES[0].candidates[0]
    archive = tmp_path / "synthetic.zip"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl")
    goals, module = _upstream_examples(17)
    digest = _synthetic_checkout(archive, module)
    code = catalog.AdmissionCode
    unbound = admission.screen_arena_b(candidate, archive, log=log, expected_sha256=digest)
    assert unbound.code == code.REJ_HASH_MISMATCH
    automatic = _verified_formal(candidate, archive, digest, log)
    assert automatic.code == code.ELIG_PASS and tuple(dict(automatic.challenge_receipts)) == tuple(goals)
    replay = _verified_formal(candidate, archive, digest, log, challenges=dict(reversed(tuple(goals.items()))))
    assert replay.family == automatic.family and replay.bundles == automatic.bundles
    assert replay.challenge_receipts == automatic.challenge_receipts
    for omitted in ("Sample.p2", "Sample.p18"):
        subset = {k: v for k, v in goals.items() if k != omitted}
        result = _verified_formal(candidate, archive, digest, log, challenges=subset)
        assert result.code == code.REJ_CHALLENGE_TYPE_MISMATCH and not result.bundles
    goals, module = _upstream_examples(33)
    digest = _synthetic_checkout(archive, module)
    capped = _verified_formal(candidate, archive, digest, log)
    assert tuple(dict(capped.challenge_receipts)) == tuple(goals)[:32]
    assert Counter(dict(capped.bundles).values()) == {"Cal": 4, "D1": 8, "D2": 8, "Eval": 8, "Regression": 4}
    _, module = _upstream_examples(15)
    digest = _synthetic_checkout(archive, module)
    assert _verified_formal(candidate, archive, digest, log).code == code.REJ_INSUFFICIENT_GROUPS


def test_stage0_has_no_sealed_catalog_reference():
    for path in Path(admission.__file__).parent.glob("*.py"):
        content = path.read_text(encoding="utf-8").lower()
        assert all(term not in content for term in ("holdout", "cai_" + "v3"))
