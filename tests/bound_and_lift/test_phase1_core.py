"""Phase-1 scheduling, causal contrasts, rival parity, and persisted diagnostics."""

import hashlib
import json
import math
from collections import Counter
from functools import wraps
from types import SimpleNamespace

import numpy as np
import pytest

from bound_and_lift import runner
from bound_and_lift.arenas.arena1a_rijke import RijkeArena, RijkeBox, RijkeInstance
from bound_and_lift.arenas.arena2_opamp import Arena2Adapter
from bound_and_lift.arenas.arena3_grid import GridArena
from bound_and_lift.core import engine
from bound_and_lift.core.stats import factorial_2x2x2
from bound_and_lift.core.types import (
    PHASE1_ARM_NAMES, BoxSpec, Candidate, CertStatus, DelegateEvent, EvalResult,
    RefinementResult, ResourceCutRow, RoutedStaticRivalAdapter, ViolationCert,
)


VERIFIED = CertStatus.VERIFIED
NUMERICAL = CertStatus.NUMERICAL
SUPPORTS = ((), ("a",), ("b",), ("c",), ("d",), ("e",), ("f",))


class Catalogue:
    """Two passes, a closed class, and a partially closed multi-box class."""

    model_version = "catalogue"
    units = "J"
    no_solution_floor = -100.

    def __init__(self):
        self.counts = Counter()
        self.hints = []
        self.cpu = 0.

    def get_boxes(self):
        return [BoxSpec(box, group, upper, VERIFIED, SUPPORTS, scope_fingerprint=box)
                for box, group, upper in [
                    ("z1", "z", 5.), ("a", "a", 10.), ("removed", "m", -math.inf),
                    ("b", "b", 10.), ("z2", "z", -math.inf), ("z3", "z", 5.),
                ]]

    def compute_box_bound(self, box, rows, rng):
        self.cpu += 1 / 1024
        return box.initial_upper_bound, VERIFIED

    def refine(self, box, support, start, deadline_sec, *, ranking_hint, rng, **kwargs):
        self.cpu += 1 / 32
        self.hints.append(ranking_hint)
        key = box.box_id, support
        self.counts[key] += 1
        candidate = Candidate(*key, (rng.random(),), {})
        ev = EvalResult(str(candidate.x), 0., 0., 0., True, False, NUMERICAL)
        return RefinementResult(candidate, ev, exhausted=self.counts[key] == 2)

    def extract_violation_cert(self, candidate, ev, cache):
        self.cpu += 1 / 1024
        if candidate.is_null:
            return ViolationCert("failure", candidate.box_id, (), (), {"a": 100.}, None, (),
                                 (), NUMERICAL, 0., scope_fingerprint=candidate.box_id)

    def prove_resource_rows(self, candidate, cert):
        self.cpu += 1 / 1024
        # Exercise the second score update and both independent sources of exclusions.
        cert.status = VERIFIED
        cert.ranking_scores = {"e": 200.}
        cert.excluded_supports = (("b",),)
        return (ResourceCutRow("row", candidate.box_id, 0., {}, 1., VERIFIED, "finite", 0.,
                               scope_fingerprint=candidate.box_id, excluded_supports=(("d",),)),)


def _catalogue_search(monkeypatch, arm):
    arena = Catalogue()
    monkeypatch.setattr(engine, "time", SimpleNamespace(
        process_time=lambda: arena.cpu, perf_counter=lambda: arena.cpu,
    ))
    search = engine._Search(arena, arm, "finite", 19, engine._Budget(10.), None, None, 2, "two_level")
    result = search.run()
    assert not result.extra["timed_out"]
    return search, result


def _shuffle(items, *parts):
    digest = hashlib.sha256(json.dumps(("finite", 19, *parts), separators=(",", ":")).encode())
    np.random.default_rng(int.from_bytes(digest.digest()[:16], "big")).shuffle(items)


@pytest.mark.parametrize("arm", PHASE1_ARM_NAMES[:4])
def test_full_roster_and_surviving_permutations_are_canonical(monkeypatch, arm):
    search, result = _catalogue_search(monkeypatch, arm)
    boxes = search.arena.get_boxes()
    roster = sorted({box.class_id for box in boxes})
    _shuffle(roster, "class_roster")
    bounds, cuts = arm.startswith("A1"), arm.endswith("_cuts") or arm == "A0_cuts_only"
    if bounds:
        roster.remove("m")
        roster.sort(key=lambda group: group == "z")
    assert result.extra["initial_class_order"] == roster
    for group in {box.class_id for box in boxes}:
        members = [box for box in boxes if box.class_id == group]
        actual = [(row["box_id"], row["support"]) for row in result.trace
                  if row["box_id"] in {box.box_id for box in members}]
        expected = []
        for index in range(2):
            pairs = [(box, s) for box in members for s in box.supports]
            _shuffle(pairs, "class_order", group, index)
            live = {b.box_id for b in members if not bounds or b.initial_upper_bound > -math.inf}
            expected.extend((b.box_id, ()) for b in members if b.box_id in live)
            expected.extend((b.box_id, s) for b, s in reversed(pairs)
                            if b.box_id in live and s and not (cuts and s in (("b",), ("d",))))
        assert actual == expected


@pytest.mark.parametrize("arm", ["A0_cuts_only", "A1_bound_cuts", "A2_routing_cuts"])
def test_feedback_does_not_enable_ranking_or_bounds(monkeypatch, arm):
    search, result = _catalogue_search(monkeypatch, arm)
    ledger = result.ledger
    assert ledger.n_resource_rows > 0 and ledger.cert_sec > 0 and ledger.proof_sec > 0
    assert ledger.n_support_cuts == 2 * ledger.n_resource_rows
    assert (ledger.relaxation_sec > 0) == (arm == "A1_bound_cuts")
    if arm == "A2_routing_cuts":
        assert any(hint == {"a": 100., "e": 200.} for hint in search.arena.hints)
    else:
        assert all(box.scores == {} for box in search.boxes)
        assert all(hint is None for hint in search.arena.hints)
    # Exhaustion and proof work are distinct from the two calls on each live support.
    assert sum(dt for _, _, dt in result.extra["pre_ff_support_cpu"]) == (
        ledger.eval_lift_sec + ledger.eval_base_sec)
    assert len(result.extra["visited_supports"]) * 2 == ledger.n_evals


@pytest.mark.parametrize("ranked", [False, True])
def test_stale_support_consumes_no_ranked_or_random_turn(ranked):
    spec = BoxSpec("tile", "class", 10., VERIFIED, (("best",), ("last",), ("stale",)))
    box = engine._Box(spec, list(spec.supports), scores={"best": 10., "stale": 20.})
    group = engine._ClassState([box], class_id=spec.class_id, ranked_turn=ranked)
    group.pending = {(spec.box_id, s): box for s in spec.supports}
    box.exclude((("stale",),))
    assert group.next_pair("finite", 19)[1] == (("best",) if ranked else ("last",))
    assert group.ranked_turn is not ranked and group.pass_idx == 0
    assert len(group.pending) == 1


def test_factorial_effects_and_joint_max_t():
    # The coefficients of B, R, C, BR, RC, BC, BRC are 4, 3, 5, 7, 11, 13, 17.
    scale = np.array([1., 2., 3., 4., 5.])
    scores = {arm: value * scale for arm, value in zip(
        PHASE1_ARM_NAMES, (20, 24, 25, 42, 23, 39, 34, 80, 19),
    )}
    # Give the full cell independent variation without changing any target mean.
    scores["M_full"] += np.array([1., -1., 0., 2., -2.])
    expected = {
        "conditional_effects": {
            "R_given_B0C0": 3, "B_given_R0C0": 4, "C_given_B0R0": 5,
            "C_given_B0R1": 16, "B_given_R1C0": 11, "C_given_B1R1": 46,
            "Scheduler_A0_minus_B2": 1,
        },
        "main_effects": {"R_main": 16.25, "B_main": 18.25, "C_main": 21.25},
        "interactions": {"I_BR": 7, "I_RC": 11, "I_BC": 13, "I_BRC": 17},
    }
    result = factorial_2x2x2(scores, n_boot=512, seed=17)
    assert result["n_instances"] == 5 and result["critical_value"] > 0
    for group, effects in expected.items():
        assert result[group].keys() == effects.keys()
        for name, coefficient in effects.items():
            row = result[group][name]
            assert row["mean_diff"] == coefficient * scale.mean()
            assert row["p_sign"] == {"one_sided": 1 / 32, "two_sided": 1 / 16}
            half_width = result["critical_value"] * row["se"]
            assert row["ci"] == pytest.approx((row["mean_diff"] - half_width,
                                              row["mean_diff"] + half_width))
            assert 0 < row["p_max_t"] <= 1
    del scores["B2_flat_joint"]
    assert "Scheduler_A0_minus_B2" not in factorial_2x2x2(scores, n_boot=8)["conditional_effects"]
    del scores["M_full"]
    with pytest.raises(ValueError, match="M_full"):
        factorial_2x2x2(scores)


def test_static_scores_reorder_pending_lifts_only_and_keep_original_ties():
    def extract(candidate, ev):
        return ViolationCert("test", candidate.box_id, (), (), {"b": 1., "a": 1.}, (),
                             (("a", "b"),), (), VERIFIED, 0., scope_fingerprint="local")

    routing = engine._StaticRouting(extract)
    original = [(), ("z",), ("b",), ("a", "b"), ("a",)]
    visits = routing.ordered("tile", original)
    assert next(visits) == ()
    point = Candidate("tile", (), (), {})
    ev = EvalResult("fail", 0., 0., 0., True, False, NUMERICAL)
    routing.observe(point, ev, "foreign")
    assert not routing.scores
    routing.observe(point, ev, "local")
    assert list(visits) == [("a", "b"), ("b",), ("a",), ("z",)]
    assert list(routing.ordered("other", original)) == original


@pytest.mark.parametrize("arena_id", ["1a", "2", "3"])
def test_static_routed_bills_extraction_and_preserves_zero_score_prefix(arena_id, monkeypatch):
    if arena_id == "1a":
        tile = RijkeBox(1., .06, (.7, .7), (.25, .25), omega_pi=(1., 1.),
                        zeta=(.12, .12), b=(.5, .5))
        arena = RijkeArena(RijkeInstance(), [tile])
    elif arena_id == "2":
        arena = Arena2Adapter()
    else:
        arena = GridArena(cold_start=True, stock_controls_fixed=True)
        arena.prewarm()
    assert isinstance(arena, RoutedStaticRivalAdapter)

    # Match observation count instead of relying on machine speed or equal elapsed time.
    def prefix(delegate):
        @wraps(delegate)
        def stream(*args, **kwargs):
            n = 0
            for item in delegate(*args, **kwargs):
                if not isinstance(item, DelegateEvent):
                    if n == 12:
                        return
                    n += 1
                yield item
        return stream

    for name in ("run_static_rival", "run_static_routed_rival"):
        monkeypatch.setattr(arena, name, prefix(getattr(arena, name)))

    def run(arm):
        result = engine.run_arm(arena, arm, instance_id="static", seed=14, cpu_deadline_sec=10.)
        ledger = result.ledger
        assert ledger.n_evals == len(result.trace) == 12
        assert ledger.n_rejected_foreign_rows == ledger.n_false_cut_flags == 0
        assert ledger.proof_sec > 0 and ledger.relaxation_sec > 0
        assert 0 < ledger.total_cpu_sec <= ledger.cpu_deadline_sec
        assert ledger.cert_sec >= 0
        if arm == "D_static_routed" and ledger.n_failures:
            assert ledger.cert_sec > 0
        return result

    static = run("D_static")
    routed = run("D_static_routed")
    assert static.ledger.cert_sec == 0
    assert [row.row_id for row in routed.resource_rows] == [row.row_id for row in static.resource_rows]
    extract = arena.extract_violation_cert

    def zero_scores(c, ev):
        cert = extract(c, ev)
        if cert is not None:
            cert.ranking_scores = dict.fromkeys(cert.ranking_scores, 0.)
        return cert

    monkeypatch.setattr(arena, "extract_violation_cert", zero_scores)
    tied = run("D_static_routed")
    assert tied.extra["visited_supports"] == static.extra["visited_supports"]
    assert tied.extra["frontier"] == static.extra["frontier"]
    assert tied.returned_candidate == static.returned_candidate
    assert [step["candidate_id"] for step in tied.trace] == [step["candidate_id"] for step in static.trace]
    for field in ("cuts", "support_cuts"):
        def decisions(result):
            return [(c.box_id, c.support, c.upper_bound, c.proof_refs, c.incumbent_witness_id)
                    for c in getattr(result, field)]

        assert decisions(tied) == decisions(static)


def test_phase1_runner_round_trip(tmp_path, monkeypatch):
    monkeypatch.delenv("SCHEDULEURM_PROGRESS_FILE", raising=False)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    args = ["run", "--arena", "2", "--split", "phase1_dev", "--arms", "phase1",
            "--n-instances", "2", "--seeds", "0,1", "--cpu-deadline", ".04",
            "--out-dir", str(tmp_path)]
    assert runner.main(args) == 0
    files = list((tmp_path / "runs").glob("*.json"))
    assert len(files) == 4 * len(PHASE1_ARM_NAMES)
    for path in files:
        record = json.loads(path.read_text())
        assert record["schema_version"] == 7 and record["split"] == "phase1_dev"
        assert record["design"]["arms"] == list(PHASE1_ARM_NAMES)
        assert "visited_supports" in record and "pre_ff_support_cpu" in record
    timestamps = {p: p.stat().st_mtime_ns for p in files}
    assert runner.main([*args, "--resume"]) == 0
    assert timestamps == {p: p.stat().st_mtime_ns for p in files}
    out, md = tmp_path / "summary.json", tmp_path / "summary.md"
    assert runner.main(["summarize", "--arena", "2", "--in-dir", str(tmp_path),
                        "--out-json", str(out), "--out-md", str(md)]) == 0
    report = json.loads(out.read_text())
    assert report["schema_version"] == 7 and report["matrix"]["complete"]
    for metric in ("value", "feas"):
        result = report[f"factorial_2x2x2_{metric}"]
        assert result["n_instances"] == 2 and result["n_matched_seeds"] == 4
        assert "Scheduler_A0_minus_B2" in result["conditional_effects"]
        assert "B_main" in result["main_effects"] and "I_BRC" in result["interactions"]
    rank = report["rank_overlap_diagnostics"]
    assert rank["n_matched_seeds"] == 4 and 0 <= rank["rho_trap"] <= 1
    assert "I_BRC" in md.read_text() and "rho_trap" in md.read_text()
