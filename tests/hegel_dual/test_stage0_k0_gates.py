"""K0-1 gates on local, synthetic inputs only."""

import json
import os
import subprocess
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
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
    CoherentFinitePopulationDesign, SingleWriterOwnershipError, SingleWriterStage0Authority,
)
from hegel_dual.stage0.structural_maps import (
    ArenaAClaim, ArenaAMap, ArenaBMap, claim_id, source_refutation, target_exclusion,
)


def _stage0_state():
    return CoreState(
        claims=(ClaimRecord("q", "src"), ClaimRecord("wrapper", "dst", claim_version="v2")),
        contexts=(ContextRecord("src", "d0"), ContextRecord("dst", "d1")),
    )


def _stage0_contract(experiment_id, blocks=("a", "b"), j=1):
    return StatisticalTestDescriptor(
        experiment_id, j, "fixed", 1, "q", "v1", (None, None, None), "d0",
        "mean loss", 1, "fraction", Fraction(1, 10), 10, blocks, blocks, "predeclared",
    )


# Each interpreter starts with genuinely empty M0 tables. The winner keeps
# ownership until the other interpreter reports refusal, even on a slow host.
_STAGE0_RACER = """
import json, os, sys, time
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
    writer = SingleWriterStage0Authority(experiment, root, initial)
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
    experiment = str(uuid4())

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
        SingleWriterStage0Authority(experiment, tmp_path)
    assert marker.read_bytes() == before


def test_stage0_fork_cannot_inherit_writer(tmp_path):
    d = _stage0_contract(str(uuid4()))
    with SingleWriterStage0Authority(d.experiment_id, tmp_path, _stage0_state()) as writer:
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
            d = _stage0_contract(str(uuid4()))
            with SingleWriterStage0Authority(d.experiment_id, tmp_path, _stage0_state()) as writer:
                writer.allocate(d)
                assert writer.submit_statistical_observation(d, "a", 1).verdict == "UNKNOWN"
                ready = Barrier(2)

                def submit(_):
                    ready.wait(timeout=5)
                    return writer.submit_statistical_observation(d, "b", 1).verdict

                assert sorted(pool.map(submit, range(2))) == ["PROMOTION_DENIED", "S_MINUS_STAT"]
                assert writer.core_writes == writer.flat_writes == 1


def test_stage0_t2_04a_and_04b_immutable_binding(tmp_path):
    d = _stage0_contract(str(uuid4()))
    second = _stage0_contract(d.experiment_id, ("lost", "x", "y", "z"), j=2)
    with SingleWriterStage0Authority(d.experiment_id, tmp_path, _stage0_state()) as writer:
        writer.allocate(d)
        writer.allocate(second)
        with pytest.raises(SingleWriterOwnershipError, match="PROMOTION_DENIED"):
            SingleWriterStage0Authority(d.experiment_id, tmp_path)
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
        other = TestAllocationRegistry(d.experiment_id)
        other.allocate(second)
        for block in second.reveal_order:
            substituted = other.observe(2, block, 1)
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
    d = _stage0_contract(str(uuid4()), tuple(str(i) for i in range(9)))
    other = _stage0_contract(d.experiment_id, ("0",), j=2)
    with SingleWriterStage0Authority(d.experiment_id, tmp_path, _stage0_state()) as writer:
        writer.register_episode("fold2", _stage0_state())
        writer.allocate(d)
        writer.allocate(other, episode_id="fold2")
        submit = writer.submit_statistical_observation
        assert submit(d, "0", 1).spent == 2
        assert submit(other, "0", 1).verdict == "PROMOTION_DENIED"
        with pytest.raises(ValueError):
            writer.register_episode("fold3", _stage0_state())
        with pytest.raises(ValueError):
            writer.allocate(replace(other, test_index=3))
        with pytest.raises(ValueError):
            writer.declare_unavailable(1, "8")
        for block in d.reveal_order[1:8]:
            assert submit(d, block, 1).verdict == "S_MINUS_STAT"
        assert submit(d, "8", 1).verdict == "BUDGET_EXHAUSTED"
        assert writer.core_writes == writer.flat_writes == 7


def test_stage0_without_replacement_coherent_population(tmp_path):
    frozen = sha256(b"precommitted predictor").hexdigest()
    plan = CoherentFinitePopulationDesign(
        ("a", "missing", "b", "c", "d"), frozen, "tape-0", Fraction(1, 2), ("missing",),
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
    d = replace(_stage0_contract(str(uuid4()), plan.eligible_blocks),
                reveal_order=plan.reveal_order, null_p=plan.null_p, stake_rule=2)
    with SingleWriterStage0Authority(d.experiment_id, tmp_path, _stage0_state()) as writer:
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
    assert not replace(conversion, target=replace(scaled, intercept=1.5)).verify()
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


def test_k0_external_catalog_and_disjoint_selection():
    code = catalog.AdmissionCode
    frozen = (
        ("Array.Lemmas", "Vector.Lemmas", "List.Lemmas", "Mathlib.Data.List.GetD"),
        ("RBMap.Lemmas", "AssocList", "HashMap", "Mathlib.Data.Finmap"),
        ("Int.Lemmas", "Nat.Gcd", "Rat.Lemmas", "Mathlib.Data.Int.ModEq"),
        ("BitVec.Lemmas", "UInt", "ByteArray", "Mathlib.Data.ZMod.Defs"),
        ("Fin.Lemmas", "Range.Lemmas", "Ord.Basic", "Mathlib.Order.Interval.Finset.Nat"),
    )
    for family, names in zip(catalog.ARENA_B_CLASSES, frozen, strict=True):
        assert family.primary_modules == tuple("Batteries.Data." + name for name in names[:3])
        assert family.reserve_module == names[-1]
        assert [c.rank for c in family.candidates] == [1, 2, 3, 4]
        for candidate in family.candidates:
            assert candidate.tag == "v4.35.0" and candidate.license == "Apache-2.0"
            repo = "mathlib4" if candidate.rank == 4 else "batteries"
            assert candidate.repository == "leanprover-community/" + repo

    def screen(candidate, claimed):
        if candidate.class_rank == 1 or (candidate.class_rank, candidate.rank) == (2, 1):
            return code.ELIG_PASS, ("Batteries.Shared",)
        assert "Batteries.Shared" in claimed
        if candidate.class_rank == 3 and candidate.rank < 4:
            return code.REJ_ELAB_FAIL, ()
        return code.ELIG_PASS, ()

    roster = catalog.select_arena_b(screen)
    assert roster.status == "PASS"
    assert [c.rank for c in roster.selected] == [1, 2, 4, 1, 1]
    assert roster.attempts[1][1] == code.REJ_DEPENDENCY_OVERLAP
    exhausted = catalog.select_arena_b(lambda c, claimed: (code.REJ_UNAVAILABLE, ()))
    assert exhausted.status == "HOLD" and exhausted.code == code.REJ_EXHAUSTED_ROSTER_HOLD
    assert len(exhausted.attempts) == 4


def test_k0_append_only_admission_log(tmp_path):
    code = catalog.AdmissionCode
    assert {c.value for c in code} == {
        "ELIG_PASS", "REJ_LICENSE", "REJ_UNAVAILABLE", "REJ_HASH_MISMATCH", "REJ_NON_MEASURED",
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
        expected_sha256=sha256(b"abcdef").hexdigest(),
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
    unknown, calls, _ = _mock_download(tmp_path, [_HTTPBody()])
    assert unknown.code == catalog.AdmissionCode.REJ_UNAVAILABLE and len(calls) == 1
    ok, _, _ = _mock_download(tmp_path, [_HTTPBody(**{"Content-Length": "6"}), _HTTPBody(b"abcdef")],
                              max_local_bytes=5, allow_large_local=True)
    assert ok.code == catalog.AdmissionCode.ELIG_PASS


def test_k0_resume_and_shared_retry_budget(tmp_path):
    responses = [
        TimeoutError(), _HTTPBody(**{"Content-Length": "6"}), _HTTPBody(b"abc"), TimeoutError(),
        _HTTPBody(b"def", status=206, **{"Content-Range": "bytes 3-5/6", "Content-Length": "3"}),
    ]
    receipt, calls, pauses = _mock_download(tmp_path, responses)
    assert receipt.code == catalog.AdmissionCode.ELIG_PASS and receipt.byte_count == 6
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
    assert calls[-1] == ("GET", "bytes=3-", 7) and receipt.code == catalog.AdmissionCode.ELIG_PASS
    assert (tmp_path / "artifact.zip").read_bytes() == b"abcdef"


@pytest.mark.parametrize(("body", "code"), [(b"abcde!", "REJ_HASH_MISMATCH"), (b"abcdef!", "REJ_UNAVAILABLE")])
def test_k0_no_publication_on_invalid_payload(tmp_path, body, code):
    receipt, _, _ = _mock_download(tmp_path, [_HTTPBody(**{"Content-Length": "6"}), _HTTPBody(body)])
    assert receipt.code == code and not (tmp_path / "artifact.zip").exists()
    if code == "REJ_HASH_MISMATCH":
        assert receipt.sha256 == sha256(body).hexdigest()


def test_k0_redirects_preserve_head_and_never_redirect_get():
    redirect = admission._HeadRedirect()
    url = "https://example.invalid/source"
    new_url = url + ".zip"
    for method in ("GET", "HEAD"):
        request = admission.Request(url, method=method)
        follow = redirect.redirect_request(request, None, 302, "", {}, new_url)
        if method == "HEAD":
            assert follow.full_url == new_url and follow.get_method() == "HEAD"
        else:
            assert follow is None


def test_diag_repeat_preserves_live_production_allocation():
    d = _stage0_contract(str(uuid4()))
    production = TestAllocationRegistry(d.experiment_id)
    pair = PairedExecution(replace(_stage0_state(), allocation=production))
    production.allocate(d)
    first = production.observe(1, "a", 1)
    action = ActionTuple("ATTEMPT_CANDIDATE", "q")
    pair.commit(action, ObservationRecord(bet=first), "prefix", registry=production)
    initial = production.checkpoint()
    for _ in range(4):
        checks = suite.allocation_checks()
        assert set(checks) == {"T2-04A", "T2-04B"}
        assert all(r["passed"] and not r["evidence_writes"] for r in checks.values())
        assert suite._d02()["passed"]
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
    for roster in (catalog.select_arena_a(lambda _: "ELIG_PASS"),
                   catalog.select_arena_b(lambda *_: ("ELIG_PASS", ()))):
        folds = admission.assign_outer_folds(roster)
        assert len(set(folds)) == len(roster.selected)
        assert folds == admission.assign_outer_folds(replace(roster, selected=roster.selected[::-1]))
    with pytest.raises(ValueError):
        admission.assign_outer_folds(catalog.select_arena_a(lambda _: "REJ_LICENSE"))


def test_offline_arena_a_independent_hash_replay_and_group_support(tmp_path):
    code = catalog.AdmissionCode
    source = catalog.ARENA_A_PRIMARY[4]
    archive = tmp_path / "drift.zip"
    payload = b"synthetic raw component"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        output.writestr("batch.dat", payload)
    url = "https://example.invalid/drift.zip"
    files = {url: archive}
    rows = tuple(admission.ParsedRow({"Batch": i, "S1_f1": "opaque"}, str(i), f"id{i}", i >= 7)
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
    assert screen([replace(r, unit_id="same") for r in rows]).code == code.REJ_DEPENDENCY_OVERLAP
    assert screen([replace(r, available=i < 7) for i, r in enumerate(rows)]).code == code.REJ_INSUFFICIENT_GROUPS
    eligible = screen([replace(r, available=i < 8) for i, r in enumerate(rows)])
    assert eligible.code == code.ELIG_PASS and set(dict(eligible.bundles)) == set("12345678")


def _synthetic_checkout(path, module, *, toolchain="v4.35.0", license_text=None):
    with zipfile.ZipFile(path, "w") as release:
        release.writestr("batteries-4.35.0/LICENSE", license_text or "Apache License Version 2.0, January 2004")
        release.writestr("batteries-4.35.0/lean-toolchain", "leanprover/lean4:" + toolchain)
        release.writestr("batteries-4.35.0/Batteries/Sample.lean", "import Init\n")
        release.writestr("batteries-4.35.0/Batteries/Data/Array/Lemmas.lean", module)
    return sha256(path.read_bytes()).hexdigest()


def test_offline_batteries_checkout_kernel_receipts_and_lineage(tmp_path):
    code = catalog.AdmissionCode
    candidate = catalog.ARENA_B_CLASSES[0].candidates[0]
    archive = tmp_path / "synthetic.zip"
    log = catalog.AppendOnlyAdmissionLog(tmp_path / "log.jsonl")
    challenges = {f"Sample.p{i}": f"∀ n : Nat, n ≤ n + {i}" for i in range(2, 18)}
    module = "import Batteries.Sample\n" + "".join(
        f"theorem {name} : {q} := fun n => Nat.le_add_right n _\n" for name, q in challenges.items())
    digest = _synthetic_checkout(archive, module)

    def screen(goals=challenges, expected=digest, claimed=()):
        return admission.screen_arena_b(candidate, archive, challenges=goals, log=log,
                                        expected_sha256=expected, claimed=claimed)

    result = screen(dict(reversed(tuple(challenges.items()))))
    assert result.code == code.ELIG_PASS, log.path.read_text()
    assert result.lineage == ("Batteries.Data.Array.Lemmas", "Batteries.Sample")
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
        release.writestr("batteries-4.35.0/Batteries/Leak.lean", "import Batteries.Data.Array.Lemmas\n")
    leaked = admission.screen_arena_b(
        candidate, archive, challenges=challenges, log=log, background=("Batteries.Leak",),
        expected_sha256=sha256(archive.read_bytes()).hexdigest())
    assert leaked.code == code.REJ_DEPENDENCY_OVERLAP and not leaked.challenge_receipts
    collision = module + "theorem Sample.alias : ∀ n : Nat, min n 0 = 0 := Nat.min_zero\n"
    assert screen({**challenges, "Sample.alias": "∀ n : Nat, min n 0 = 0"},
                  _synthetic_checkout(archive, collision)).code == code.REJ_DEPENDENCY_OVERLAP
    first = json.loads(log.path.read_text().splitlines()[0])
    assert first["tag"] == "v4.35.0" and first["sha256"] == digest
    assert first["url"] == "https://github.com/leanprover-community/batteries/archive/refs/tags/v4.35.0.zip"


def test_stage0_has_no_sealed_catalog_reference():
    for path in Path(admission.__file__).parent.glob("*.py"):
        content = path.read_text(encoding="utf-8").lower()
        assert all(term not in content for term in ("holdout", "cai_" + "v3"))
