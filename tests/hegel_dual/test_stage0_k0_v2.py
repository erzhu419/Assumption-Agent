"""Synthetic K0 v2.0 tests and pinned type-only replay. No admitted demand or production reservation."""

import json
import multiprocessing
import os
import pwd
import random
import shutil
import subprocess
import sys
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile, ZipInfo

import pytest

from hegel_dual.adapters import PairedExecution
from hegel_dual.controls.flat_exact import flat_update_context
from hegel_dual.core import engine
from hegel_dual.core.schema import (
    ActionTuple, ClaimRecord, ContextRecord, CoreState, EvidenceRecord, EvidenceStatus,
    ObservationRecord, StatisticalTestDescriptor, VerifierReceipt, canonical_semantic_hash,
)
from hegel_dual.stage0 import CostPlan
from hegel_dual.stage0 import arena_a_v2_models as models
from hegel_dual.stage0 import arena_b_v2_formal as formal
from hegel_dual.stage0 import k0_3_census as inspector
from hegel_dual.stage0 import k0_v2_census as census
from hegel_dual.stage0 import k0_v2_manifest as v2_manifest
from hegel_dual.stage0 import structural_maps as formal_maps
from hegel_dual.stage0.authority import (
    DETERMINISTIC_DESCRIPTIVE, INDEPENDENT_ENTROPY_COMMITTED,
    CoherentFinitePopulationDesign, SingleWriterStage0Authority, canonical_reveal_order,
    derive_committed_rng_tape,
)
from hegel_dual.stage0.k0_admission import ParsedRow


def _model_claim(family="CONVEX", **overrides):
    population = models.PopulationScope("D1", "unmodified", models.K0_C0_WITNESS_VIEW,
                                        frozenset({"c1"}), (), "CLIENT_LOCAL")
    value = Fraction(1) if family in {"PIECEWISE_HINGE", "BOUNDED_SLOPE_AFFINE", "LIPSCHITZ"} else None
    claim = models.ModelClassClaim("synthetic", population, "x", "V", "y", "A", "t", (0, 2),
                                   family, value, Fraction(1, 4), "Quarter-ampere band")
    return replace(claim, **overrides)


def _synthetic_record(*args):
    return models.ExactRecord(*args, project_id="synthetic", split="D1",
                              evidence_view_id=models.K0_C0_WITNESS_VIEW, covariate_unit="V",
                              response_unit="A", transform_digest="synthetic")


def _model_rows(ys=(0, 1, 0), client="c1"):
    return tuple(_synthetic_record(f"r{i}", client, Fraction(i), Fraction(y))
                 for i, y in enumerate(ys))


def _model_map(source, target):
    return models.ModelClassPositiveMap(source, target, "MODEL_RESTRICTION")


def _model_state(mapping, receipt):
    claims = tuple(ClaimRecord(models.model_class_claim_id(q), "panel")
                   for q in (mapping.source, mapping.target))
    record = EvidenceRecord("exact", receipt.claim_id, receipt.context_digest, receipt.status, receipt)
    return CoreState(claims, (ContextRecord("panel", receipt.context_digest),), (record,))


def test_option3_convex_to_affine_preserves_hinge_and_distinct_local_client():
    convex, affine, hinge = (_model_claim(f) for f in ("CONVEX", "AFFINE", "PIECEWISE_HINGE"))
    rows = _model_rows()
    index = {r.row_id: r for r in rows}
    cert = models.find_farkas_certificate(convex, rows)
    matrix, bound = models.reconstruct_linear_system(convex, rows)
    assert all(type(v) is Fraction and v >= 0 for v in cert.multipliers)
    assert all(type(v) is Fraction for vector in (*matrix, bound) for v in vector)
    for col in zip(*matrix, strict=True):
        assert sum(a*b for a, b in zip(cert.multipliers, col, strict=True)) == 0
    assert sum(a*b for a, b in zip(cert.multipliers, bound, strict=True)) == Fraction(-1, 2)
    assert models.verify_farkas_certificate(convex, cert, index)["verified"]
    mapping = _model_map(convex, affine)
    source = models.source_model_refutation(convex, cert, index, "context")
    state = _model_state(mapping, source)
    receipt = models.target_model_exclusion(mapping, state, "exact", cert, index)
    assert receipt.claim_id == models.model_class_claim_id(affine)
    assert receipt.verified and receipt.entailment_checked and receipt.neg_rechecked
    assert receipt.dependencies == (("exact", state.evidence[0].version),
                                    *((f"claim:{c.claim_id}", c.claim_version) for c in state.claims))
    assert all(r.x - 2*max(0, r.x-1) == r.y for r in rows)
    assert models.find_farkas_certificate(hinge, rows) is None
    assert not _model_map(affine, hinge).verify()
    assert not _model_map(convex, hinge).verify()
    other = replace(affine, population=replace(affine.population, member_clients=frozenset({"c2"})))
    assert not _model_map(convex, other).verify()
    assert models.find_farkas_certificate(other, _model_rows((0, 0, 0), "c2")) is None


def test_statistical_alarms_are_irrelevant_and_cannot_replace_the_exact_witness():
    mapping = _model_map(_model_claim(), _model_claim("AFFINE"))
    rows = _model_rows()
    index = {r.row_id: r for r in rows}
    cert = models.find_farkas_certificate(mapping.source, rows)
    source = models.source_model_refutation(mapping.source, cert, index, "context")
    state = _model_state(mapping, source)

    def reuse(s, witness=cert, records=index):
        return models.target_model_exclusion(mapping, s, "exact", witness, records)

    reference = reuse(state)
    assert reference is not None
    for status in (EvidenceStatus.S_MINUS_STAT, EvidenceStatus.UNKNOWN, EvidenceStatus.STALE):
        alarm = VerifierReceipt("stat", source.claim_id, source.context_digest, status, verified=True)
        alarms = tuple(EvidenceRecord(f"alarm{i}", alarm.claim_id, alarm.context_digest, status, alarm)
                       for i in range(20))
        mixed = replace(state, evidence=alarms + state.evidence)
        assert reuse(mixed) == reference
        assert reuse(mixed, witness=None) is None
        assert reuse(mixed, records={}) is None
        assert reuse(replace(mixed, evidence=(replace(alarms[0], evidence_id="exact"),))) is None
        assert reuse(replace(mixed, revoked=("exact",))) is None
        assert reuse(replace(mixed, contexts=(ContextRecord("panel", "changed"),))) is None
        assert reuse(mixed, records={**index, "r1": replace(rows[1], y=2)}) is None
        assert models.source_model_refutation(mapping.source, alarm, index, "context") is None


@pytest.mark.parametrize("family,ys", [
    ("CONSTANT", (1, 2)), ("NONDECREASING", (2, 0)), ("NONINCREASING", (0, 2)),
    ("NONDECREASING_AFFINE", (2, 0)), ("NONINCREASING_AFFINE", (0, 2)),
    ("BOUNDED_SLOPE_AFFINE", (2, 0)), ("BOUNDED_SLOPE_AFFINE", (0, 2)),
    ("LIPSCHITZ", (2, 0)), ("LIPSCHITZ", (0, 2)),
    ("CONVEX", (0, 1, 0)), ("CONCAVE", (1, 0, 1)), ("AFFINE", (0, 1, 0)),
    ("NONDECREASING_AFFINE", (0, 0, 2)), ("NONINCREASING_AFFINE", (2, 0, 0)),
    ("BOUNDED_SLOPE_AFFINE", (0, 1, 0)), ("PIECEWISE_HINGE", (0, 1, 0, 2)),
])
def test_exact_model_family_witnesses_and_inconclusive_flat_records(family, ys):
    claim, rows = _model_claim(family, guard=(0, 3)), _model_rows(ys)
    cert = models.find_farkas_certificate(claim, rows)
    assert cert is not None and cert == models.find_farkas_certificate(claim, reversed(rows))
    verified = models.verify_farkas_certificate(claim, cert, {r.row_id: r for r in rows})
    assert verified["verified"] and not any(verified["lambda_M"]) and verified["lambda_b"] < 0
    assert models.find_farkas_certificate(claim, _model_rows((0, 0, 0, 0))) is None


@pytest.mark.parametrize("family", models.MODEL_FAMILIES)
def test_repeated_x_contradiction_survives_precommitted_cap_for_every_family(family):
    claim = _model_claim(family, guard=(0, 300))
    rows = (*_model_rows([0]*301), _synthetic_record("last", "c1", 300, 1))
    cert = models.find_farkas_certificate(claim, rows)
    assert cert.certificate_kind == "REPEATED_X"
    assert cert.row_ids == ("r300", "last")
    assert cert == models.find_farkas_certificate(claim, reversed(rows), max_records_cap=2)
    assert models.verify_farkas_certificate(claim, cert, {r.row_id: r for r in rows})["verified"]


@pytest.mark.parametrize("family", ["CONSTANT", "NONDECREASING", "NONDECREASING_AFFINE",
                                    "LIPSCHITZ", "BOUNDED_SLOPE_AFFINE"])
def test_geometric_search_passes_over_repeated_extremes(family):
    claim = _model_claim(family, tolerance=100)
    rows = (_synthetic_record("a", "c1", 0, 300), _synthetic_record("b", "c1", 1, 400),
            _synthetic_record("c", "c1", 1, 0))
    assert models.find_farkas_certificate(claim, rows).certificate_kind == "REPEATED_X"
    cert = models.find_farkas_certificate(claim, rows, allow_repeated_x=False)
    assert cert.certificate_kind == family and cert.row_ids == ("a", "c")
    assert cert == models.find_farkas_certificate(claim, reversed(rows), allow_repeated_x=False)
    assert models.find_farkas_certificate(claim, rows[1:], allow_repeated_x=False) is None


@pytest.mark.parametrize("family", models.MODEL_FAMILIES)
def test_every_admissible_family_separates_on_realized_support(family):
    source = _model_claim(family, tolerance=1000)
    for other in models.MODEL_FAMILIES:
        target = _model_claim(other, tolerance=1000)
        mapping = models.ModelClassPositiveMap(source, target, "FAMILY_RESTRICTION")
        if not mapping.verify():
            continue
        check = models.verify_design_separation(mapping, [3, 2, 1, 1, 0, -1])
        assert check["verified"] and check["target_check"]["lambda_b"] < 0
        assert set(check["points"]) <= {0, 1, 2}
        assert all(abs(y-f) <= source.tolerance for y, f in zip(check["synthetic_y"], check["source_fit"]))
        assert not models.verify_design_separation(mapping, [1, 1, 1])["verified"]
        needs_bend = (other == "AFFINE" or family in {"NONDECREASING", "NONINCREASING", "LIPSCHITZ"}
                      and other != "CONSTANT")
        assert models.verify_design_separation(mapping, [0, 2])["verified"] == (not needs_bend)


def test_design_separation_uses_normalized_units_interior_knot_and_strict_slope_gap():
    hinge = _model_claim("PIECEWISE_HINGE", guard=(0, 2000), covariate_unit="mV", family_param=1000)
    affine = _model_claim("AFFINE")
    mapping = _model_map(hinge, affine)
    for xs in ((0, 500, 1000), (1010, 1200, 1400), (-1, 0, 1500, 2500)):
        assert not models.verify_design_separation(mapping, xs)["verified"]
    assert models.verify_design_separation(mapping, (0, 500, 1500))["verified"]
    assert not models.verify_design_separation(_model_map(_model_claim("CONVEX"), affine), (0, 1))["verified"]
    assert models.verify_design_separation(_model_map(affine, _model_claim("CONSTANT")), (0, 1))["verified"]
    for family in ("BOUNDED_SLOPE_AFFINE", "LIPSCHITZ"):
        source = _model_claim(family, family_param=Fraction(1, 10**20))
        for target in {family, "BOUNDED_SLOPE_AFFINE"}:
            bounded = _model_claim(target, family_param=source.family_param/2)
            assert models.verify_design_separation(_model_map(source, bounded), (0, 1))["verified"]
        zero = replace(source, family_param=0)
        assert not models.verify_design_separation(_model_map(zero, _model_claim("CONSTANT")), (0, 1))["verified"]


def test_farkas_equality_missing_duplicate_forged_and_out_of_scope_rows_fail_closed():
    claim = _model_claim()
    rows = _model_rows()
    index = {r.row_id: r for r in rows}
    cert = models.find_farkas_certificate(claim, rows)
    equality = replace(claim, tolerance=Fraction(1, 2))
    result = models.verify_farkas_certificate(equality, cert, index)
    assert result["lambda_b"] == 0 and not result["verified"]
    assert models.find_farkas_certificate(equality, rows) is None
    for changed in [
        replace(cert, row_ids=("r1",)), replace(cert, row_ids=("r0", "r0", "r2")),
        replace(cert, row_ids=("r0", "r1", "missing")), replace(cert, multipliers=()),
        replace(cert, multipliers=(Fraction(0),)*7),
        *(replace(cert, multipliers=(v, *cert.multipliers[1:])) for v in
          (Fraction(-1), Fraction(3), 0.5, 1)),
    ]:
        assert not models.verify_farkas_certificate(claim, changed, index)["verified"]
    for changed in [replace(rows[1], x=3), replace(rows[1], client_id="c2"),
                    replace(rows[1], row_id="r2")]:
        assert not models.verify_farkas_certificate(claim, cert, {**index, "r1": changed})["verified"]
    for changes in [dict(condition_filter=(("species", "X"),)), dict(split="Eval"),
                    dict(split="Cal"), dict(evidence_view_id="CONFIRMATION_STAT_VIEW")]:
        other = replace(claim, population=replace(claim.population, **changes))
        assert not models.verify_farkas_certificate(other, cert, index)["verified"]
    with pytest.raises(ValueError):
        replace(claim, tolerance=0.25)
    with pytest.raises(ValueError):
        replace(rows[1], y=1.0)


def test_parameter_sharing_authorizes_only_covered_rows_and_conditions():
    convex, affine = _model_claim(), _model_claim("AFFINE")
    both = frozenset({"c1", "c2"})
    pool = replace(convex.population, member_clients=both, param_sharing="SHARED_POOLED")
    assert _model_map(convex, replace(affine, population=pool)).verify()
    assert not _model_map(convex, replace(affine, population=replace(pool, param_sharing="CLIENT_LOCAL"))).verify()
    assert not _model_map(replace(convex, population=pool), affine).verify()
    for changes in [dict(split="D2"), dict(stream_kind="intervened"),
                    dict(condition_filter=(("species", "X"),))]:
        assert not _model_map(convex, replace(affine, population=replace(affine.population, **changes))).verify()
    for changes in [dict(project_id="other"), dict(response_time_index="t+1"),
                    dict(covariate="other"), dict(response="other"), dict(covariate_unit="A"),
                    dict(response_unit="W"), dict(claim_scope_class="CONDITIONAL_MEAN"),
                    dict(guard=(1, 4)), dict(tolerance=Fraction(1, 3))]:
        assert not _model_map(convex, replace(affine, **changes)).verify()
    mixed = (_synthetic_record("a", "c1", 0, 1), _synthetic_record("b", "c2", 0, 2))
    shared = replace(convex, population=pool)
    local = replace(convex, population=replace(pool, param_sharing="CLIENT_LOCAL"))
    cert = models.find_farkas_certificate(shared, mixed)
    assert cert and models.find_farkas_certificate(local, mixed) is None
    assert not models.verify_farkas_certificate(local, cert, {r.row_id: r for r in mixed})["verified"]


@pytest.mark.parametrize("source_family,target_family,allowed", [
    ("NONDECREASING", "AFFINE", False), ("NONINCREASING", "AFFINE", False),
    ("LIPSCHITZ", "AFFINE", False), ("AFFINE", "PIECEWISE_HINGE", False),
    ("PIECEWISE_HINGE", "AFFINE", True), ("NONDECREASING", "NONDECREASING_AFFINE", True),
    ("NONINCREASING", "NONINCREASING_AFFINE", True), ("CONCAVE", "AFFINE", True),
    ("CONVEX", "NONINCREASING_AFFINE", True), ("AFFINE", "BOUNDED_SLOPE_AFFINE", True),
    ("LIPSCHITZ", "BOUNDED_SLOPE_AFFINE", True), ("CONCAVE", "CONVEX", False),
    ("NONDECREASING", "CONSTANT", True), ("AFFINE", "AFFINE", False),
])
def test_model_inclusion_table(source_family, target_family, allowed):
    assert _model_map(_model_claim(source_family), _model_claim(target_family)).verify() is allowed


@pytest.mark.parametrize("src,dst,scale", [
    ("V", "mV", 1000), ("A", "mA", 1000), ("MPa", "Pa", 1000000), ("day", "hour", 24),
    ("mg/m³", "μg/m³", 1000), ("m/day", "mm/day", 1000), ("kW", "W", 1000),
    ("kΩ", "Ω", 1000), ("m/s²", "m/s²", 1), ("1", "1", 1), ("%", "‰", 10),
])
def test_model_exact_units(src, dst, scale):
    assert models.convert_value(1, src, dst) == scale
    assert models.convert_delta(1, dst, src) == Fraction(1, scale)


def test_kelvin_normalization_and_proper_restrictions_after_units():
    origin = Fraction(5463, 20)
    assert models.convert_value(0, "°C", "K") == origin
    assert models.convert_value(origin, "K", "°C") == 0
    assert models.convert_delta(1, "°C", "K") == 1
    with pytest.raises(ValueError):
        models.convert_delta(1, "°C", "V")
    c = _model_claim("PIECEWISE_HINGE", covariate_unit="°C", response_unit="°C")
    k = replace(c, covariate_unit="K", response_unit="K", guard=(origin, origin+2),
                family_param=origin+1)
    v = _model_claim("LIPSCHITZ", response_unit="°C")
    mv = replace(v, covariate_unit="mV", guard=(0, 2000), family_param=Fraction(1, 1000),
                 response_unit="K")
    for source, equivalent in ((c, k), (v, mv)):
        assert models.model_class_claim_id(source) == models.model_class_claim_id(equivalent)
        assert not _model_map(source, equivalent).verify()
        assert _model_map(source, replace(equivalent, tolerance=Fraction(1, 5))).verify()
    assert _model_map(v, replace(mv, family_param=Fraction(1, 2000))).verify()
    assert not _model_map(v, replace(mv, family_param=Fraction(1, 500))).verify()
    assert models.demand_ladder_key(v, mv, "restriction") == models.demand_ladder_key(
        replace(v, guard=(0, 1), tolerance=0), replace(mv, tolerance=0), "restriction")


def test_hydraulic_raw_decimal_means_preserve_exact_prefix_and_late_window(tmp_path):
    path = tmp_path / "hydraulic.zip"
    tokens = ["0.1"]*19 + ["0.2"] + ["unobserved"]*30 + ["0.3"]*10
    with ZipFile(path, "w") as archive:
        archive.writestr("TS1.txt", " ".join(tokens))
    [(early, late)] = models.extract_hydraulic_exact_prefix(path)
    assert early == Fraction(21, 200) and late == Fraction(3, 10)
    assert early != Fraction.from_float(float(early))
    assert models.hydraulic_means(tokens[:50] + ["unobserved"]*10, include_response=False) == (early, None)


def test_project_preflight_secondary_controls_and_covariate_only_transition():
    specs = models.ARENA_A_V2_SPECS
    assert set(specs) == {"1", "3", "4", "5", "6", "7", "8", "R1"}
    for rank, spec in specs.items():
        assert models.validate_arena_a_question_spec(rank, spec.covariate, spec.response)
        assert spec.purpose and spec.tolerance_justification and all(type(t) is Fraction for t in spec.tolerances)
    assert specs["6"].condition_fields == ("wconfid",)
    with pytest.raises(ValueError, match="mechanical sum-of-squares identity forbidden"):
        models.validate_arena_a_question_spec("6", ("x", "y", "z"), "rms_mag")
    assert models.validate_arena_a_question_spec("6", "rms_mag_prev", "rms_mag")
    rows = _model_rows()
    for report in [models.PhysicalSpecBoundControl(0, 0).evaluate(rows),
                   models.ResponseFreeIntervalControl(0, 1).evaluate([r.x for r in rows])]:
        assert report["counts_toward_k0_minima"] is False and report["breaches"] == 1
    result = models.verify_arena_a_v2_transition([2, 0, 1, 1], 1)
    assert result["verified"] and result["embedding_verified"] and result["determinant"] == 1
    assert result["discrepancy"] == Fraction(1, 2)
    for xs in [[1, 2, 3], [0, 0, 2], [0, 1], []]:
        assert not models.verify_arena_a_v2_transition(xs, 1)["verified"]


_SYNTHETIC_ENTROPY = "ab" * 32


def _abstract_allocations():
    ranks = list(models.ARENA_A_V2_SPECS)
    labels = {f"{s}-{i}": s for s in ("D1", "D2", "Eval") for i in range(8)}
    arena = dict(selected=ranks, folds=ranks[::-1], sources={})
    rows = []
    for rank in ranks:
        receipt = dict(sha256=sha256(rank.encode()).hexdigest(), bytes=123)
        arena["sources"][rank] = dict(bundles=dict(labels), table_sha256="b"*64,
                                      assets=[dict(receipt=receipt)])
        n = 120 if rank in {"6", "7", "R1"} else 40
        for i, (client, split) in enumerate(labels.items()):
            rows.extend((rank, split, client, "unit", i*n+k) for k in range(n))
    v2_manifest.prior._assign("A", arena)
    return arena, rows


def test_view_partition_is_exact_order_independent_and_rejects_row_aliases():
    panel = v2_manifest
    rows = [("rank", split, "c", "u", i + offset * 30)
            for offset, split in enumerate(("D1", "D2", "Eval", "Cal")) for i in range(30)]
    views = panel.partition_evidence_views(rows)
    assert views == panel.partition_evidence_views(reversed(rows))
    witness, stat = views[panel.K0_C0_WITNESS_VIEW], views[panel.CONFIRMATION_STAT_VIEW]
    assert witness.isdisjoint(stat) and {r[1] for r in witness} == {"D1", "D2"}
    assert witness | stat == {r for r in rows if r[1] != "Cal"}
    assert all(r in stat for r in rows if r[1] == "Eval")
    for row in rows[:60]:
        digest = sha256(panel.canonical_json(("k0_v2_view", *row))).digest()
        assert (row in stat) == bool(digest[-1] & 1)
    with pytest.raises(ValueError, match="repeated parser row"):
        panel.partition_evidence_views([*rows, ("rank", "D2", "c", "other", 1)])


def test_paid_plan_binds_all_allocations_after_partition_and_replays_tape():
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(CostPlan(51, 1, 2), arena_a=arena, rows=rows,
                                        randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    assert audit["verdict"] == "PASS" and audit["n"] == 25
    assert audit["randomization_mode"] == "INDEPENDENT_ENTROPY_COMMITTED"
    assert audit["inferential_finite_population_allowed"] is True
    assert audit == panel.compute_v2_power_plan(arena_a=arena, rows=reversed(rows),
                                               randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    paid = audit["paid_action_schedule"]
    assert paid["zero_spare_capacity"] and paid["free_fits"] == paid["free_checks"] == paid["free_recovery_probes"] == 0
    assert "initialization" in paid["fixed_unit"] and "registration" in paid["fixed_unit"]
    assert [c["j"] for c in audit["cases"]] == list(range(1, 21))
    roster = dict(selected=arena["selected"], sources={
        rank: dict(bundles=arena["sources"][rank]["bundles"]) for rank in arena["selected"]})
    assert audit["arena_a_roster"] == roster
    assert audit["arena_a_roster_sha256"] == panel._digest(roster)
    used = set()
    for case in audit["cases"]:
        assert case["arena_a_roster"] == roster
        assert case["arena_a_roster_sha256"] == audit["arena_a_roster_sha256"]
        assert case["eligible_blocks_available"] >= 25 and case["N_eligible"] == 20
        scope = dict(project_rank=case["project_rank"], split=case["split"],
                     view=panel.CONFIRMATION_STAT_VIEW, order="unit_id, parser_row_index",
                     stride=2 if case["project_rank"] in {"6", "7", "R1"} else 1)
        assert case["population_scope"] == scope
        selected = [case["block_rows"][key] for key in case["block_ids"]]
        assert selected == sorted(selected, key=lambda block: block[0][3:])
        assert case["block_ids"] == [panel._digest((panel.PROTOCOL_VERSION, scope, block))
                                     for block in selected]
        commitment = panel._digest((panel.PROTOCOL_VERSION, case["j"], case["bundle_id"], scope,
                                    case["block_ids"], case["predictor_digest"], case["loss_spec"],
                                    case["missingness"], case["arena_a_roster_sha256"],
                                    case["eligible_blocks_available"], case["eligible_blocks_sha256"],
                                    case["calendar_predecessors"]))
        assert case["commitment_digest"] == commitment
        assert case["cohort_scope"] == "PROJECT_SPLIT_CONFIRMATION_PREFIX"
        assert case["estimand_scope"] == "split_prefix_confirmation_cohort_not_client_specific"
        clients = [block[-1][2] for block in selected]
        assert case["nominal_bundle_client_id"] == case["client_id"]
        assert case["nominal_client_blocks_in_selected"] == clients.count(case["client_id"])
        assert case["represented_clients_in_selected"] == sorted(set(clients))
        assert case["measured_commitments"] == dict(losses_observed=0, committed_losses={})
        assert case["hypothetical_alternatives"] == {
            **audit["alternatives"], "finite_population": {"counts": {"1": 11, "0": 9}}}
        assert case["m_j"] == 1 and case["schedule_feasible"]
        assert case["bounded_loss"] and case["missingness"] and case["rng_tape"]
        assert all(Fraction(c["lower_bound"]) >= Fraction(9, 10) for c in case["checks"].values())
        assert len(set(case["block_ids"])) == len(case["reveal_order"]) == 25
        assert set(case["block_ids"]) == set(case["reveal_order"]) == case["block_rows"].keys()
        assert [p["block_id"] for p in case["paid_probes"]] == case["reveal_order"]
        assert sum(p["cost"] for p in case["paid_probes"]) + paid["fixed_cost"] == 51
        for block in case["block_rows"].values():
            assert len(block) == (2 if case["project_rank"] in {"6", "7", "R1"} else 1)
            for record in block:
                assert panel.row_view(tuple(record)) == panel.CONFIRMATION_STAT_VIEW
                assert tuple(record) not in used
                used.add(tuple(record))
        finite = case["finite_population"]
        paid_order = case["block_ids"].copy()
        random.Random(case["rng_tape"]).shuffle(paid_order)
        assert paid_order == case["reveal_order"]
        for schedule, purpose, ids in ((case, "k0_v2_paid", case["block_ids"]),
                                       (finite, "k0_v2_finite", finite["eligible_blocks"])):
            context = (panel.PROTOCOL_VERSION, purpose, case["j"], case["bundle_id"])
            assert (schedule["protocol_version"], schedule["schedule_purpose"],
                    schedule["test_index"], schedule["variant_id"]) == context
            assert tuple(schedule["tape_context"]) == context
            assert schedule["randomization_entropy_hex"] == _SYNTHETIC_ENTROPY
            assert schedule["commitment_digest"] == commitment
            assert schedule["rng_tape"] == panel._digest((
                "coherent_finite_rng_tape", ids, case["predictor_digest"], commitment,
                _SYNTHETIC_ENTROPY, context))
        assert finite["rng_tape"] != case["rng_tape"]
        assert finite["eligible_blocks"] == case["block_ids"][:20]
        finite_order = finite["eligible_blocks"].copy()
        random.Random(finite["rng_tape"]).shuffle(finite_order)
        assert finite_order == finite["reveal_order"]
        assert len(finite["reveal_order"]) == finite["N_eligible"] == 20
        assert sorted(finite["committed_losses"].values()) == ["0"]*9 + ["1"]*11
    assert any(c["nominal_client_blocks_in_selected"] == 0 for c in audit["cases"])
    assert Fraction(audit["cases"][-1]["checks"]["stochastic"]["power"]) > Fraction(91, 100)


def _synthetic_contract(experiment_id, case, finite):
    schedule = case["finite_population"] if finite else case
    ids = schedule["eligible_blocks"] if finite else case["block_ids"]
    # Only this synthetic writer supplies a test loss table for the paid plan.
    losses = ({k: Fraction(z) for k, z in schedule["committed_losses"].items()} if finite
              else dict.fromkeys(ids, Fraction(0)))
    design = CoherentFinitePopulationDesign(
        tuple(ids), schedule["predictor_digest"], schedule["rng_tape"], Fraction(case["p_j"]),
        test_index=schedule["test_index"], variant_id=schedule["variant_id"],
        protocol_version=schedule["protocol_version"], schedule_purpose=schedule["schedule_purpose"],
        randomization_mode=schedule["randomization_mode"], committed_losses=losses,
        randomization_entropy_hex=schedule["randomization_entropy_hex"],
        commitment_digest=schedule["commitment_digest"], tape_context=schedule["tape_context"])
    descriptor = StatisticalTestDescriptor(
        experiment_id, case["j"], case["bundle_id"], case["m_j"], "q", "v1", (None, None, None),
        "synthetic", case["estimand_scope"], 1, "fraction", design.null_p, Fraction(case["stake"]),
        tuple(ids), tuple(schedule["reveal_order"]), "predeclared")
    assert descriptor.block_universe == design.eligible_blocks
    assert descriptor.reveal_order == design.reveal_order == canonical_reveal_order(ids, design.rng_tape)
    return descriptor, design


def _synthetic_writer(tmp_path):
    state = CoreState((ClaimRecord("q", "ctx"),), (ContextRecord("ctx", "synthetic"),))
    return SingleWriterStage0Authority(f"stage0:{uuid4()}", state, cost_plan=CostPlan(51, 1, 2),
                                       lock_dir=tmp_path, allow_test_lock_dir=True)


@pytest.mark.parametrize("finite", [False, True], ids=["paid-25", "hypothetical-20"])
def test_all_twenty_schedules_round_trip_through_single_writer(tmp_path, finite):
    arena, rows = _abstract_allocations()
    audit = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                              randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    with _synthetic_writer(tmp_path) as writer:
        for case in json.loads(v2_manifest.canonical_json(audit))["cases"]:
            descriptor, design = _synthetic_contract(writer.experiment_id, case, finite)
            assert design.N_eligible == (20 if finite else 25)
            writer.allocate(descriptor, design=design, schedule=case)
            assert writer._registry.descriptors[case["j"]] == descriptor
            assert writer._designs[case["j"]] == design
        assert set(writer._registry.descriptors) == set(range(1, 21))
        assert writer.core_writes == writer.flat_writes == 0


@pytest.mark.parametrize("finite", [False, True], ids=["paid-25", "hypothetical-20"])
def test_allocation_twenty_cannot_authorize_another_contract(tmp_path, finite):
    arena, rows = _abstract_allocations()
    audit = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                              randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    first, case = audit["cases"][0], audit["cases"][-1]
    with _synthetic_writer(tmp_path) as writer:
        desc, design = _synthetic_contract(writer.experiment_id, case, finite)
        assert desc.test_index == design.test_index == 20
        registry = writer._registry
        initial = registry.tape

        def refuse(d=desc, plan=design, schedule=case):
            with pytest.raises(ValueError):
                writer.allocate(d, design=plan, schedule=schedule)
            assert registry.tape is initial and registry.alpha_spent == 0
            assert not registry.descriptors and not registry.consumed_blocks and not writer._designs
            assert writer.core_writes == writer.flat_writes == 0

        refuse(replace(desc, test_index=1))
        refuse(replace(desc, variant_id=first["bundle_id"]))
        refuse(schedule=None)
        refuse(replace(desc, test_index=1), plan=None, schedule=None)
        generic_context = ("generic", "generic_finite_population", 1, desc.variant_id)
        generic_commitment = canonical_semantic_hash((
            "generic_finite_commitment", 1, desc.variant_id, design.eligible_blocks, design.predictor_digest))
        generic_tape = derive_committed_rng_tape(
            design.eligible_blocks, design.predictor_digest, generic_commitment, _SYNTHETIC_ENTROPY,
            tape_context=generic_context)
        generic = replace(design, test_index=1, protocol_version="generic", schedule_purpose=generic_context[1],
                          commitment_digest=generic_commitment, tape_context=generic_context, rng_tape=generic_tape)
        refuse(replace(desc, test_index=1, reveal_order=generic.reveal_order), generic, schedule=None)
        refuse(schedule=first)
        refuse(schedule=case["finite_population"])
        refuse(replace(desc, reveal_order=desc.reveal_order[::-1]))
        refuse(replace(desc, block_universe=desc.block_universe[::-1]))
        for change in (dict(test_index=True), dict(test_index=0), dict(variant_id=" "),
                       dict(protocol_version="generic"), dict(schedule_purpose="other")):
            with pytest.raises(ValueError):
                replace(design, **change)

        # Recompute the permutation and descriptor as well, so consistency of
        # these three submitted values alone cannot reject the substitution.
        other_purpose = "k0_v2_paid" if finite else "k0_v2_finite"
        for change in (dict(commitment_digest=first["commitment_digest"]),
                       dict(schedule_purpose=other_purpose), dict(predictor_digest="d"*64),
                       dict(randomization_entropy_hex="cd"*32), dict(test_index=1),
                       dict(variant_id=first["bundle_id"]), dict(raw_blocks=design.raw_blocks[::-1])):
            fields = {key: change.get(key, getattr(design, key)) for key in (
                "protocol_version", "schedule_purpose", "test_index", "variant_id")}
            context = tuple(fields.values())
            tape = derive_committed_rng_tape(
                change.get("raw_blocks", design.raw_blocks), change.get("predictor_digest", design.predictor_digest),
                change.get("commitment_digest", design.commitment_digest),
                change.get("randomization_entropy_hex", design.randomization_entropy_hex), tape_context=context)
            forged = replace(design, **change, tape_context=context, rng_tape=tape)
            refuse(replace(desc, test_index=forged.test_index, variant_id=forged.variant_id,
                           block_universe=forged.eligible_blocks, reveal_order=forged.reveal_order), forged)

        tape = derive_committed_rng_tape(design.eligible_blocks, design.predictor_digest,
                                         design.commitment_digest, design.randomization_entropy_hex)
        with pytest.raises(ValueError):
            replace(design, tape_context=(), rng_tape=tape)
        forged = replace(design)
        object.__setattr__(forged, "tape_context", ())
        object.__setattr__(forged, "rng_tape", tape)
        object.__setattr__(forged, "reveal_order", canonical_reveal_order(design.eligible_blocks, tape))
        refuse(replace(desc, reveal_order=forged.reveal_order), forged)

        for field, value in (("protocol_version", "v1.4"), ("test_index", 1), ("variant_id", "other"),
                             ("randomization_mode", DETERMINISTIC_DESCRIPTIVE), ("tape_context", ()),
                             ("schedule_purpose", other_purpose), ("commitment_digest", first["commitment_digest"]),
                             ("randomization_entropy_hex", "cd"*32), ("predictor_digest", "e"*64),
                             ("rng_tape", "f"*64), ("reveal_order", list(reversed(desc.reveal_order)))):
            changed = deepcopy(case)
            record = changed["finite_population"] if finite else changed
            record[field] = value
            refuse(schedule=changed)
        refuse(schedule=dict(case, j=1))
        refuse(schedule=dict(case, bundle_id=first["bundle_id"]))
        refuse(schedule=dict(case, loss_spec={**case["loss_spec"], "scale": "2"}))
        refuse(schedule=dict(case, missingness="other"))
        # Both the design and its claimed schedule carry the substituted
        # commitment. Only replay of the underlying allocation can detect it.
        forged = v2_manifest._finalize_allocation(
            dict(case, commitment_digest=first["commitment_digest"]), _SYNTHETIC_ENTROPY)
        refuse(*_synthetic_contract(writer.experiment_id, forged, finite), schedule=forged)
        writer.allocate(desc, design=design, schedule=case)
        assert registry.descriptors == {20: desc} and registry.alpha_spent == Fraction(1, 8400)


def test_registered_audit_is_atomic_detached_and_cannot_be_overridden(tmp_path):
    arena, rows = _abstract_allocations()
    audit = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                              randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    other = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex="cd"*32)
    with _synthetic_writer(tmp_path) as writer:
        cases = audit["cases"]
        for invalid in (cases[:-1], cases[::-1], [*cases[:-1], other["cases"][-1]]):
            with pytest.raises(ValueError):
                writer.register_v2_schedules(dict(audit, cases=invalid))
            assert not writer._registered_schedules and not writer._registry.descriptors
        desc, design = _synthetic_contract(writer.experiment_id, cases[-1], True)
        writer.register_v2_schedules(audit)
        with pytest.raises(ValueError):
            writer.register_v2_schedules(other)
        cases[-1]["finite_population"]["reveal_order"].reverse()
        alt = other["cases"][-1]
        other_desc, other_design = _synthetic_contract(writer.experiment_id, alt, True)
        for record in (None, alt):
            with pytest.raises(ValueError):
                writer.allocate(other_desc, design=other_design, schedule=record)
        assert not writer._registry.descriptors and writer._registry.alpha_spent == 0
        writer.allocate(desc, design=design)
        assert writer._registry.descriptors == {20: desc}


def _case_parser_rows(case):
    return {(row[0], row[4]) for block in case["block_rows"].values() for row in block}


def _admission_state(writer):
    registry = writer._registry
    return (frozenset(writer._v2_parser_rows), dict(writer._v2_client_splits),
            frozenset(writer._v2_eligible_digests),
            frozenset(writer._v2_bundle_ids), writer._v2_entropy, dict(writer._registered_schedules),
            writer._v2_arena_a_roster_sha256, dict(writer._descriptor_snapshots), dict(writer._design_snapshots),
            writer._registered_audit_snapshot, writer._registered_audit_sha256,
            registry.tape, registry.alpha_spent, dict(registry.descriptors), dict(writer._designs),
            frozenset(registry.consumed_blocks), writer.core_writes, writer.flat_writes)


@pytest.mark.parametrize("conflict", ["parser", "represented", "nominal", "entropy", "roster"])
def test_cross_allocation_conflicts_are_atomic_on_both_admission_paths(tmp_path, conflict):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    first, second = audit["cases"][:2]
    entropy = _SYNTHETIC_ENTROPY
    if conflict == "parser":
        shift = {"D1": 960, "D2": -960}
        rows = [(r, s, c, u, k + (shift.get(s, 0) if r == "R1" else 0)) for r, s, c, u, k in rows]
    elif conflict == "entropy":
        entropy = "cd"*32
    elif conflict == "roster":
        # Change a different project's draw without changing either allocation's rows or owner.
        arena["sources"]["5"]["bundles"]["extra"] = "D1"
        panel.prior._assign("A", arena)
    else:
        # D1-0 supplies rows. The nominal D1-6 supplies none.
        client = "D1-0" if conflict == "represented" else first["nominal_bundle_client_id"]
        assert (client in first["represented_clients_in_selected"]) == (conflict == "represented")
        swap = {client: "D2-0", "D2-0": client}
        source = arena["sources"]["R1"]
        source["bundles"] = {swap.get(c, c): s for c, s in source["bundles"].items()}
        panel.prior._assign("A", arena)
        rows = [(r, s, swap.get(c, c) if r == "R1" else c, u, k) for r, s, c, u, k in rows]
    other = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=entropy)
    assert audit["verdict"] == other["verdict"] == "PASS"
    conflicting = other["cases"][1]
    assert len(_case_parser_rows(first) & _case_parser_rows(conflicting)) == (14 if conflict == "parser" else 0)
    if conflict in {"represented", "nominal"}:
        assert client in conflicting["represented_clients_in_selected"]
    if conflict == "roster":
        assert conflicting["bundle_id"] == second["bundle_id"]
        assert conflicting["block_rows"] == second["block_rows"]
        assert conflicting["arena_a_roster_sha256"] != second["arena_a_roster_sha256"]
        assert conflicting["commitment_digest"] != second["commitment_digest"]

    with _synthetic_writer(tmp_path) as writer:
        initial = _admission_state(writer)
        with pytest.raises(ValueError):
            writer.register_v2_schedules(dict(audit, cases=[first, conflicting, *audit["cases"][2:]]))
        assert _admission_state(writer) == initial
        if conflict == "roster":
            with pytest.raises(ValueError):
                writer.register_v2_schedules(dict(audit, arena_a_roster=other["arena_a_roster"],
                                                  arena_a_roster_sha256=other["arena_a_roster_sha256"]))
            assert _admission_state(writer) == initial
        writer.register_v2_schedules(audit)
        assert writer._v2_arena_a_roster_sha256 == audit["arena_a_roster_sha256"]

    for finite in (False, True):
        with _synthetic_writer(tmp_path) as writer:
            def admit(case):
                descriptor, design = _synthetic_contract(writer.experiment_id, case, finite)
                writer.allocate(descriptor, design=design, schedule=case)

            submitted = deepcopy(first)
            admit(submitted)
            submitted["block_rows"].clear()
            submitted["represented_clients_in_selected"].clear()
            submitted["arena_a_roster"]["sources"].clear()
            assert writer._v2_parser_rows == _case_parser_rows(first)
            assert writer._v2_arena_a_roster_sha256 == first["arena_a_roster_sha256"]
            before = _admission_state(writer)
            with pytest.raises(ValueError):
                admit(conflicting)
            assert _admission_state(writer) == before
            admit(second)
            assert writer._registry.alpha_spent == Fraction(1, 30)


@pytest.mark.parametrize("field", ["base_bundles", "unmodified", "transition_clients",
                                   "impossible_twins", "resolvable_twins"])
def test_power_plan_replays_every_roster(field):
    arena, rows = _abstract_allocations()
    if field == "base_bundles":
        statistical = next(b for b in arena[field] if b.get("j") == 1)
        control = next(b for b in arena[field] if b["stratum"] == "C0"
                       and b["group"] == statistical["group"] and b["split"] == statistical["split"])
        statistical["client"], statistical["id"] = control["client"], control["id"]
    else:
        arena[field].reverse()

    with pytest.raises(ValueError):
        v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                          randomization_entropy_hex=_SYNTHETIC_ENTROPY)


def _rebuild_schedule(case, selected=None):
    """Regenerate the commitment, both tapes and the reveal orders after a substitution."""
    panel = v2_manifest
    bundle = dict(j=case["j"], id=case["bundle_id"], group=case["project_rank"],
                  split=case["split"], client=case["client_id"])
    if selected is None:
        selected = [case["block_rows"][key] for key in case["block_ids"]]
    allocation = panel._prepare_allocation(
        bundle, selected, arena_a_roster=case["arena_a_roster"], calendar_predecessors=case["calendar_predecessors"],
        available=case["eligible_blocks_available"], inventory_digest=case["eligible_blocks_sha256"])
    return panel._finalize_allocation(allocation, case["randomization_entropy_hex"])


def _reject_schedule(tmp_path, audit, forged):
    cases = list(audit["cases"])
    cases[forged["j"] - 1] = forged
    with _synthetic_writer(tmp_path) as writer:
        initial = _admission_state(writer)
        with pytest.raises(ValueError):
            writer.register_v2_schedules(dict(audit, cases=cases))
        assert _admission_state(writer) == initial
        for finite in (False, True):
            descriptor, design = _synthetic_contract(writer.experiment_id, forged, finite)
            with pytest.raises(ValueError, match="schedule"):
                writer.allocate(descriptor, design=design, schedule=forged)
            assert _admission_state(writer) == initial


def test_rehashed_schedule_requires_canonical_intervened_bundle_id(tmp_path):
    arena, rows = _abstract_allocations()
    audit = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                              randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    first, second = audit["cases"][:2]
    _reject_schedule(tmp_path, audit, _rebuild_schedule(dict(second, bundle_id=first["bundle_id"])))


def test_both_admission_paths_require_a_response_free_roster_and_matching_digest(tmp_path):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    case = audit["cases"][0]
    for change in (dict(arena_a_roster=None), dict(arena_a_roster_sha256="a"*64)):
        _reject_schedule(tmp_path, audit, dict(case, **change))
        with _synthetic_writer(tmp_path) as writer:
            initial = _admission_state(writer)
            with pytest.raises(ValueError):
                writer.register_v2_schedules(dict(audit, **change))
            assert _admission_state(writer) == initial
    roster = deepcopy(case["arena_a_roster"])
    roster["sources"][case["project_rank"]]["assets"] = [{"receipt": {"sha256": "a"*64}}]
    _reject_schedule(tmp_path, audit, _rebuild_schedule(dict(case, arena_a_roster=roster)))


@pytest.mark.parametrize("roster", ["base_bundles", "unmodified", "transition_clients",
                                    "impossible_twins", "resolvable_twins"])
def test_rehashed_schedule_requires_replayed_statistical_client(tmp_path, roster):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    case, other = next((c, b) for c in audit["cases"] for b in arena[roster]
                       if (c["project_rank"], c["split"]) == (b["group"], b["split"])
                       and b.get("stratum") != "S-")
    # Rebuild the intervened ID even for a reserved or unmodified client.
    bundle_id = panel._digest(["A", other["group"], other["split"], other["client"], "intervened"])
    forged = _rebuild_schedule(dict(case, client_id=other["client"], bundle_id=bundle_id))
    assert forged["block_ids"] == case["block_ids"] and forged["client_id"] != case["client_id"]
    _reject_schedule(tmp_path, audit, forged)


def test_rehashed_schedule_checks_each_row_owner_outside_finite_prefix(tmp_path):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    for roster in ("transition_clients", "impossible_twins", "resolvable_twins"):
        case, other = next((c, b) for c in audit["cases"] for b in arena[roster]
                           if c["project_rank"] == b["group"] and c["split"] == b["split"] == "Eval"
                           and c["population_scope"]["stride"] == 1)
        selected = deepcopy([case["block_rows"][k] for k in case["block_ids"]])
        for client in (other["client"], "D1-0", "unknown"):
            selected[-1][0][2] = client
            assert panel.row_view(selected[-1][0]) == panel.CONFIRMATION_STAT_VIEW
            _reject_schedule(tmp_path, audit, _rebuild_schedule(case, selected))


def test_every_shorter_inventory_prefix_fails_both_admission_paths(tmp_path):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    case = audit["cases"][0]
    selected = [case["block_rows"][key] for key in case["block_ids"]]
    assert case["eligible_blocks_available"] == 115 and len(selected) == 25
    for k in range(len(selected) + 1):
        forged = _rebuild_schedule(dict(case, eligible_blocks_sha256=panel._digest(selected[:k])))
        _reject_schedule(tmp_path, audit, forged)


def test_disjoint_allocations_cannot_reuse_eligible_inventory_in_either_order(tmp_path):
    arena, rows = _abstract_allocations()
    audit = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                              randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    first, second = audit["cases"][:2]
    digest = second["eligible_blocks_sha256"]
    forged = _rebuild_schedule(dict(first, eligible_blocks_sha256=digest))
    with _synthetic_writer(tmp_path) as writer:
        initial = _admission_state(writer)
        with pytest.raises(ValueError):
            writer.register_v2_schedules(dict(audit, cases=[forged, *audit["cases"][1:]]))
        assert _admission_state(writer) == initial
        writer.register_v2_schedules(audit)
        assert writer._v2_eligible_digests == {case["eligible_blocks_sha256"] for case in audit["cases"]}

    for finite in (False, True):
        for admitted, conflicting in ((second, forged), (forged, second)):
            with _synthetic_writer(tmp_path) as writer:
                descriptor, design = _synthetic_contract(writer.experiment_id, admitted, finite)
                writer.allocate(descriptor, design=design, schedule=admitted)
                assert writer._v2_eligible_digests == {digest}
                before = _admission_state(writer)
                descriptor, design = _synthetic_contract(writer.experiment_id, conflicting, finite)
                with pytest.raises(ValueError, match="eligible inventory"):
                    writer.allocate(descriptor, design=design, schedule=conflicting)
                assert _admission_state(writer) == before


def test_evidence_counts_and_detectable_confirmation_subsets_are_checked_atomically(tmp_path):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    selected = sorted(tuple(r) for case in audit["cases"] for block in case["block_rows"].values() for r in block)
    minimal = panel.compute_v2_power_plan(arena_a=arena, rows=selected, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    views = minimal["evidence_views"]
    witness, stat = panel.K0_C0_WITNESS_VIEW, panel.CONFIRMATION_STAT_VIEW
    assert views[stat] == dict(count=675, sha256=panel._digest(selected))
    interior = sorted(r for block in minimal["cases"][7]["block_rows"].values() for r in block)
    invalid = [{**views, stat: dict(views[stat], count=676)}]
    for subset in (selected[:1], selected[337:338], selected[:2], selected[-20:], interior):
        invalid.append({**views, witness: dict(count=len(subset), sha256=panel._digest(subset))})
    with _synthetic_writer(tmp_path) as writer:
        initial = _admission_state(writer)
        for changed in invalid:
            with pytest.raises(ValueError):
                writer.register_v2_schedules(dict(minimal, evidence_views=changed))
            assert _admission_state(writer) == initial
        writer.register_v2_schedules(minimal)


def test_eligible_inventory_binds_both_tapes_and_rejects_rehashed_contradictions(tmp_path):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    case = audit["cases"][0]
    selected = [case["block_rows"][k] for k in case["block_ids"]]
    assert case["eligible_blocks_available"] == 115 > len(selected)
    for change in (dict(eligible_blocks_available=116), dict(eligible_blocks_sha256="a"*64)):
        changed = dict(case, **change)
        _reject_schedule(tmp_path, audit, changed)
        rebuilt = _rebuild_schedule(changed)
        assert rebuilt["commitment_digest"] != case["commitment_digest"]
        assert rebuilt["rng_tape"] != case["rng_tape"]
        assert rebuilt["finite_population"]["rng_tape"] != case["finite_population"]["rng_tape"]
    for available, digest in ((115, panel._digest([])), (115, panel._digest(selected)),
                              (len(selected), case["eligible_blocks_sha256"])):
        changed = dict(case, eligible_blocks_available=available, eligible_blocks_sha256=digest)
        _reject_schedule(tmp_path, audit, changed)
        _reject_schedule(tmp_path, audit, _rebuild_schedule(changed))


def test_registration_binds_both_evidence_views_and_parent_inventories(tmp_path):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    all_rows = set().union(*map(_case_parser_rows, audit["cases"]))
    assert len(all_rows) == 675
    views = audit.pop("evidence_views")
    witness, stat = panel.K0_C0_WITNESS_VIEW, panel.CONFIRMATION_STAT_VIEW
    empty = dict(count=0, sha256=panel._digest([]))
    with _synthetic_writer(tmp_path) as writer:
        initial = _admission_state(writer)

        def reject(record):
            with pytest.raises(ValueError):
                writer.register_v2_schedules(record)
            assert _admission_state(writer) == initial

        reject(audit)
        eligible_rows = sum(c["eligible_blocks_available"] * c["population_scope"]["stride"]
                            for c in audit["cases"])
        assert eligible_rows > len(all_rows)
        for invalid in (None, {stat: views[stat]}, {witness: views[witness]}, dict(views, extra=empty),
                        {**views, witness: dict(views[witness], sha256=views[stat]["sha256"])},
                        {**views, stat: empty}, {**views, stat: dict(views[stat], count=len(all_rows)-1)},
                        {**views, stat: dict(views[stat], count=eligible_rows-1)}):
            reject(dict(audit, evidence_views=invalid))
        for key, view in views.items():
            for invalid in (None, dict(count=1), dict(view, extra=1), dict(view, count=True),
                            dict(view, count=-1), dict(view, count=0), dict(view, sha256=empty["sha256"]),
                            dict(view, sha256="A"*64), dict(view, sha256="0"*63)):
                reject(dict(audit, evidence_views={**views, key: invalid}))

        audit["evidence_views"] = views
        snapshot = panel.canonical_json(audit)
        writer.register_v2_schedules(audit)
        views.clear()
        assert writer._registered_audit_snapshot == snapshot
        assert writer._registered_audit_sha256 == sha256(snapshot).hexdigest()
        assert writer._v2_parser_rows == all_rows
        for case in audit["cases"]:
            descriptor, design = _synthetic_contract(writer.experiment_id, case, finite=case["j"] % 2 == 0)
            writer.allocate(descriptor, design=design)
        assert len(writer._registry.descriptors) == len(writer._v2_bundle_ids) == 20

    # At the lower bound every confirmation row is committed and the witness view is empty.
    retained = [r for r in rows if (r[0], r[4]) in all_rows]
    minimal = panel.compute_v2_power_plan(arena_a=arena, rows=retained, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    assert minimal["evidence_views"][witness] == empty
    assert minimal["evidence_views"][stat]["count"] == len(all_rows)
    with _synthetic_writer(tmp_path) as writer:
        initial = _admission_state(writer)
        views = minimal["evidence_views"]
        for invalid in ({**views, stat: dict(views[stat], sha256="a"*64)},
                        {**views, witness: dict(views[stat])}):
            with pytest.raises(ValueError):
                writer.register_v2_schedules(dict(minimal, evidence_views=invalid))
            assert _admission_state(writer) == initial
        writer.register_v2_schedules(minimal)


def test_rehashed_reversed_lag_block_is_not_an_authenticated_schedule(tmp_path):
    arena, rows = _abstract_allocations()
    audit = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                              randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    case = next(c for c in audit["cases"] if c["population_scope"]["stride"] == 2)
    selected = [case["block_rows"][k] for k in case["block_ids"]]
    selected[0] = selected[0][::-1]
    _reject_schedule(tmp_path, audit, _rebuild_schedule(case, selected))


def test_rank6_predecessor_link_cannot_override_parser_adjacency(tmp_path):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    case = audit["cases"][7]
    selected = deepcopy([case["block_rows"][k] for k in case["block_ids"]])
    assert case["project_rank"] == "6" and [r[-1] for r in selected[0]] == [8, 9]
    selected[0][0][-1] = 1
    assert panel.row_view(selected[0][0]) == panel.CONFIRMATION_STAT_VIEW
    blocks = selected + [b for c in audit["cases"] if c is not case for b in c["block_rows"].values()]
    retained = [tuple(r) for b in blocks for r in b]
    links = {tuple(b[1]): tuple(b[0]) for b in blocks if len(b) == 2}
    for predecessors in (None, links):
        plan = panel.compute_v2_power_plan(arena_a=arena, rows=retained, lag_predecessors=predecessors,
                                           randomization_entropy_hex=_SYNTHETIC_ENTROPY)
        assert plan["verdict"] == "HOLD" and plan["cases"][7]["eligible_blocks_available"] == 24
    _reject_schedule(tmp_path, audit, _rebuild_schedule(case, selected))


@pytest.mark.parametrize("rank,j,position,ordinals", [("R1", 1, 1, (11, 15)), ("7", 16, 0, (119, 125))])
def test_interleaved_history_requires_screened_calendar_at_plan_and_admission(
        tmp_path, monkeypatch, rank, j, position, ordinals):
    from datetime import date, timedelta

    panel = v2_manifest
    arena, rows = _abstract_allocations()
    original = panel.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    case = original["cases"][j-1]
    block = case["block_rows"][case["block_ids"][position]]
    assert case["project_rank"] == rank and block[1][-1] == ordinals[1]
    block[0][-1] = ordinals[0]
    buffer, score = map(tuple, block)
    blocks = [b for c in original["cases"] for b in c["block_rows"].values()]
    retained = [tuple(r) for b in blocks for r in b]
    assert len(retained) == 675 and all(panel.row_view(r) == panel.CONFIRMATION_STAT_VIEW for r in retained)
    links = panel.LagPredecessors()
    links.update({tuple(b[1]): tuple(b[0]) for b in blocks if len(b) == 2 and b is not block})

    def plan(predecessors):
        return panel.compute_v2_power_plan(arena_a=arena, rows=retained, lag_predecessors=predecessors,
                                           randomization_entropy_hex=_SYNTHETIC_ENTROPY)

    def screen(delta):
        # Interleave a second station so both calendars produce identical parser ordinals.
        records, mask = [], {}
        offsets = {buffer[-1]: 0, score[-1]: delta, score[-1]+1: 8, score[-1]+2: 9}
        for i in range(score[-1] + 3):
            unit = buffer[3] if i in offsets else "other"
            offset = offsets.get(i, i)
            day = date(2014, 1, 1) + timedelta(days=offset)
            fields = dict(Year=day.year, Month=day.month, Day=day.day, Timestamp=day.isoformat())
            records.append(ParsedRow(fields, buffer[2], unit, False))
            mask.setdefault(unit, []).append(day.isoformat())
        fixture = _archive_fixture(rank, (), {buffer[2]: "D1"}, {"D1": len(records)})
        _set_test_mask(fixture["sources"][rank], mask)
        _set_test_mask(arena["sources"][rank], mask)
        _install_synthetic_measurements(monkeypatch, {rank: records})
        screened = deepcopy(links)
        ids = list(census._row_identities(tmp_path, fixture, lag_predecessors=screened))
        assert (ids[buffer[-1]], ids[score[-1]]) == (buffer, score)
        return screened

    standalone = plan({**links, score: buffer})
    missing = screen(2)
    assert score not in missing
    gap = plan(missing)
    adjacent = screen(1)
    assert adjacent[score] == buffer
    audit = plan(adjacent)
    assert audit["verdict"] == "PASS"
    valid = audit["cases"][j-1]
    key = valid["block_ids"][position]
    days = ["2014-01-01", "2014-01-02"]
    assert valid["calendar_predecessors"] == {key: days}
    pins = valid["arena_a_roster"]["sources"][rank]["calendar_predecessors_sha256"]
    assert pins == {"D1": panel._digest({key: days})}
    assert valid["block_rows"][key] == block
    for finite in (False, True):
        for registered in (False, True):
            with _synthetic_writer(tmp_path) as writer:
                if registered:
                    writer.register_v2_schedules(audit)
                descriptor, design = _synthetic_contract(writer.experiment_id, valid, finite)
                writer.allocate(descriptor, design=design, schedule=None if registered else valid)
                assert writer._registry.descriptors == {j: descriptor}

    # Recommit the entire 25-block allocation and both tapes even for the invalid calendars.
    for held, proof in ((standalone, {}), (gap, {key: [days[0], "2014-01-03"]}), (gap, {key: days})):
        assert held["verdict"] == "HOLD" and held["cases"][j-1]["eligible_blocks_available"] == 24
        changed = dict(valid, arena_a_roster=held["arena_a_roster"], calendar_predecessors=proof)
        _reject_schedule(tmp_path, dict(held, verdict="PASS"), _rebuild_schedule(changed))
    for proof in ({}, {key: days[::-1]}, {key: ["2014-01-02", "2014-01-03"]},
                  {key: ["2014-01-09", "2014-01-10"]}):
        forged = _rebuild_schedule(dict(valid, calendar_predecessors=proof))
        assert forged["commitment_digest"] != valid["commitment_digest"]
        _reject_schedule(tmp_path, audit, forged)
    # Even a rehashed roster pin cannot authorize a missing day or an off-mask pair.
    for pair in ([days[0], "2014-01-03"], days):
        roster = deepcopy(gap["arena_a_roster"])
        proof = {key: pair}
        roster["sources"][rank]["calendar_predecessors_sha256"] = {"D1": panel._digest(proof)}
        forged = _rebuild_schedule(dict(valid, arena_a_roster=roster, calendar_predecessors=proof))
        rehashed = dict(audit, arena_a_roster=roster, arena_a_roster_sha256=panel._digest(roster),
                        cases=[_rebuild_schedule(dict(c, arena_a_roster=roster)) for c in audit["cases"]])
        _reject_schedule(tmp_path, rehashed, forged)
    bad_roster = deepcopy(valid["arena_a_roster"])
    bad_roster["sources"][rank]["eligible_dates_sha256"] = "a"*64
    _reject_schedule(tmp_path, audit, _rebuild_schedule(dict(valid, arena_a_roster=bad_roster)))
    adjacent[score] = (*buffer[:-1], buffer[-1] - 1)
    assert plan(adjacent)["verdict"] == "HOLD"
    arena["sources"][rank]["eligible_dates_sha256"] = "a"*64
    with pytest.raises(ValueError):
        plan(adjacent)


@pytest.mark.parametrize("version", [None, "generic"])
def test_generic_commitment_binds_index_variant_and_ordered_population(tmp_path, version):
    blocks, predictor = ("a", "b"), "frozen"
    context = (version, "generic_finite_population", 2, "fixed")
    commitment = canonical_semantic_hash(("generic_finite_commitment", 2, "fixed", blocks, predictor))
    tape = derive_committed_rng_tape(blocks, predictor, commitment, _SYNTHETIC_ENTROPY, tape_context=context)
    design = CoherentFinitePopulationDesign(
        blocks, predictor, tape, Fraction(1, 10), committed_losses=dict.fromkeys(blocks, 0),
        protocol_version=version, test_index=2, variant_id="fixed", schedule_purpose=context[1],
        randomization_mode=INDEPENDENT_ENTROPY_COMMITTED, randomization_entropy_hex=_SYNTHETIC_ENTROPY,
        commitment_digest=commitment, tape_context=context)
    wrong = derive_committed_rng_tape(blocks, predictor, "a"*64, _SYNTHETIC_ENTROPY, tape_context=context)
    with pytest.raises(ValueError):
        replace(design, commitment_digest="a"*64, rng_tape=wrong)
    with _synthetic_writer(tmp_path) as writer:
        desc = StatisticalTestDescriptor(
            writer.experiment_id, 2, "fixed", 1, "q", "v1", (None, None, None), "synthetic",
            "mean", 1, "fraction", design.null_p, 1, blocks, design.reveal_order, "predeclared")
        for wrong in (replace(desc, test_index=1), replace(desc, variant_id="other")):
            with pytest.raises(ValueError):
                writer.allocate(wrong, design=design)
            assert not writer._registry.descriptors
        writer.allocate(desc, design=design)


def test_descriptive_order_cannot_authorize_finite_inference(tmp_path):
    arena, rows = _abstract_allocations()
    audit = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows)
    assert audit["randomization_mode"] == "DETERMINISTIC_DESCRIPTIVE"
    assert audit["randomization_entropy_hex"] is None
    assert audit["inferential_finite_population_allowed"] is False and audit["verdict"] == "HOLD"
    assert audit == v2_manifest.compute_v2_power_plan(arena_a=arena, rows=reversed(rows))
    with _synthetic_writer(tmp_path) as writer:
        for finite in (True, False):
            descriptor, design = _synthetic_contract(writer.experiment_id, audit["cases"][0], finite)
            with pytest.raises(ValueError, match="independent committed entropy"):
                writer.allocate(descriptor, design=design)
            with pytest.raises(ValueError, match="randomization mode"):
                replace(design, randomization_mode="OTHER")
        assert not writer._registry.descriptors


def test_descriptive_null_prefix_cannot_be_relabelled_as_independent(tmp_path):
    arena, rows = _abstract_allocations()
    case = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows)["cases"][0]
    with _synthetic_writer(tmp_path) as writer:
        desc, d = _synthetic_contract(writer.experiment_id, case, True)
        losses = {k: Fraction(int(i < 4), 2) for i, k in enumerate(desc.reveal_order)}
        assert sum(losses.values()) / len(losses) == d.null_p
        omitted = CoherentFinitePopulationDesign(
            d.raw_blocks, d.predictor_digest, d.rng_tape, d.null_p, committed_losses=losses)
        assert omitted.randomization_mode == DETERMINISTIC_DESCRIPTIVE
        with pytest.raises(ValueError, match="independent committed entropy"):
            writer.allocate(desc, design=omitted)

        provenance = dict(randomization_mode=INDEPENDENT_ENTROPY_COMMITTED,
                          test_index=d.test_index, variant_id=d.variant_id,
                          protocol_version=d.protocol_version, schedule_purpose=d.schedule_purpose,
                          randomization_entropy_hex=_SYNTHETIC_ENTROPY,
                          commitment_digest=d.commitment_digest, tape_context=d.tape_context)
        tape = derive_committed_rng_tape(d.eligible_blocks, d.predictor_digest, d.commitment_digest,
                                         _SYNTHETIC_ENTROPY, tape_context=d.tape_context)
        for changes in (dict(rng_tape=d.rng_tape), dict(randomization_entropy_hex=None),
                        dict(commitment_digest=None), dict(randomization_entropy_hex="C"*64),
                        dict(commitment_digest="a"*63), dict(commitment_digest="c"*64),
                        dict(tape_context=()), dict(predictor_digest="changed"),
                        dict(raw_blocks=d.raw_blocks[::-1])):
            with pytest.raises(ValueError, match="authenticated randomization commitment and derived tape"):
                replace(omitted, **{**provenance, "rng_tape": tape, **changes})

        # Recheck at the writer boundary even if the frozen object was modified.
        forged = replace(omitted, **provenance, rng_tape=tape)
        object.__setattr__(forged, "rng_tape", d.rng_tape)
        object.__setattr__(forged, "reveal_order", desc.reveal_order)
        with pytest.raises(ValueError, match="authenticated randomization commitment and derived tape"):
            writer.allocate(desc, design=forged)
        assert not writer._registry.descriptors and not writer._registry.consumed_blocks
        assert writer.core_writes == writer.flat_writes == 0


@pytest.mark.parametrize("bad", ["", "a"*63, "b"*65, "A"*64, "z"*64, b"c"*64, "a"*64+"\n"])
def test_malformed_randomization_entropy_fails_closed(bad):
    arena, rows = _abstract_allocations()
    with pytest.raises(ValueError, match="randomization entropy"):
        v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows, randomization_entropy_hex=bad)


@pytest.mark.parametrize(("budget", "multiplicity"), [(49, 1), (51, 2)])
def test_insufficient_power_for_short_horizon_or_extra_test(budget, multiplicity):
    arena, rows = _abstract_allocations()
    audit = v2_manifest.compute_v2_power_plan(CostPlan(budget, 1, 2), arena_a=arena,
                                              rows=rows, m_j=multiplicity,
                                              randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    last = audit["cases"][-1]
    assert audit["verdict"] == last["status"] == "HOLD"
    assert last["checks"]["stochastic"]["n"] == (budget - 1) // 2
    assert Fraction(last["checks"]["stochastic"]["power"]) < Fraction(9, 10)


@pytest.mark.parametrize("shortfall", [0, 19, 24])
def test_single_confirmation_shortage_forces_hold_without_reallocation(shortfall):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    case = next(b for b in arena["base_bundles"] if b["group"] == "1" and b["stratum"] == "S-")
    scope = case["group"], case["split"]
    excluded = {b["client"] for kind in ("transition_clients", "impossible_twins", "resolvable_twins")
                for b in arena[kind] if b["group"] == scope[0]}
    available = [r for r in rows if r[:2] == scope and r[2] not in excluded
                 and panel.row_view(r) == panel.CONFIRMATION_STAT_VIEW]
    retained = available[:shortfall] + [r for r in rows if r[:2] != scope
                                      or panel.row_view(r) == panel.K0_C0_WITNESS_VIEW]
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=retained,
                                        randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    short = audit["cases"][case["j"] - 1]
    assert audit["verdict"] == short["status"] == "HOLD"
    assert short["eligible_blocks_available"] == shortfall
    assert all(c["status"] == "PASS" for c in audit["cases"] if c != short)


def _authorization(tmp_path, head, digest):
    report, ruling = tmp_path / "tier1.md", tmp_path / "tier2.md"
    report.write_text(f"git_head = {head}\nP0_COUNT = 0\nP1_COUNT = 0\nP2_COUNT = 0\n"
                      "VERDICT = APPROVE_FOR_TIER2_TURN6\n")
    ruling.write_text(f"git_head = {head}\nmanifest_sha256 = {digest}\nK0_V2_PRODUCTION_CENSUS = GO\n")
    with subprocess.Popen(["/bin/true"]) as audit:
        assert audit.wait() == 0
    return v2_manifest.ReleaseAuthorization(
        git_head=head, manifest_sha256=digest, tier1_audit_pid=audit.pid,
        tier1_report_path=str(report), tier1_report_sha256=sha256(report.read_bytes()).hexdigest(),
        tier2_ruling_path=str(ruling), tier2_ruling_sha256=sha256(ruling.read_bytes()).hexdigest())


def test_release_authorization_is_exact_unambiguous_and_sequential(tmp_path):
    panel = v2_manifest
    auth = _authorization(tmp_path, "e"*40, "f"*64)
    record = asdict(auth)
    path = tmp_path / "release.json"

    def allowed():
        return panel.verify_release_authorization(path, auth.git_head, auth.manifest_sha256,
                                                   auth.tier1_report_sha256)

    assert not allowed()
    path.write_text(json.dumps(record))
    assert allowed()
    for name, wrong in (
        ("protocol_version", "v1.4"), ("git_head", "b"*40), ("manifest_sha256", "b"*64),
        ("tier1_report_sha256", "b"*64), ("tier1_p0", 1), ("tier1_p1", 1), ("tier1_p2", 1),
        ("tier1_p1", False), ("tier1_p2", 0.0), ("tier1_audit_terminated", False),
        ("tier2_go_verified", False), ("tier2_go_verified", 1),
        ("tier1_audit_pid", 0), ("tier1_audit_pid", True), ("tier1_audit_pid", 1),
        ("tier2_ruling_sha256", "c"*64), ("tier2_ruling_path", str(tmp_path)),
        ("tier1_report_path", str(path)),
    ):
        path.write_text(json.dumps({**record, name: wrong}))
        assert not allowed()
    for wire in ("{", "{}", "[]", '{"tier1_p0":1,' + json.dumps(record)[1:]):
        path.write_text(wire)
        assert not allowed()


def test_release_result_block_allows_consistent_markdown_references(tmp_path):
    auth = _authorization(tmp_path, "e"*40, "f"*64)
    report, ruling = Path(auth.tier1_report_path), Path(auth.tier2_ruling_path)
    report.write_text(f"- **git_head**: `{auth.git_head}`\n"
                      "The counts are P0_COUNT = 0, P1_COUNT = 0, P2_COUNT = 0.\n"
                      "```text\nP0_COUNT = 0\nP1_COUNT = 0\nP2_COUNT = 0\n"
                      "VERDICT = APPROVE_FOR_TIER2_TURN6\n```\n")
    ruling.write_text(f"**git_head** = `{auth.git_head}`\n- `manifest_sha256`: {auth.manifest_sha256}\n"
                      "K0_V2_PRODUCTION_CENSUS = GO\n")
    auth = replace(auth, tier1_report_sha256=sha256(report.read_bytes()).hexdigest(),
                   tier2_ruling_sha256=sha256(ruling.read_bytes()).hexdigest())
    path = tmp_path / "release.json"
    path.write_text(json.dumps(asdict(auth)))
    assert v2_manifest.verify_release_authorization(
        path, auth.git_head, auth.manifest_sha256, auth.tier1_report_sha256)


def test_release_markdown_wrappers_preserve_identifiers_and_result_block(tmp_path):
    auth = _authorization(tmp_path, "e"*40, "f"*64)
    report, ruling = Path(auth.tier1_report_path), Path(auth.tier2_ruling_path)
    report.write_text(f"> - <b>__git_head__</b>: `{auth.git_head}`\n"
                      "> * __P0_COUNT__ = _0_\n> + *P1_COUNT* = **0**\n"
                      "> <i>P2_COUNT</i> = <code>0</code>\n"
                      "> _VERDICT_ = __APPROVE_FOR_TIER2_TURN6__\n")
    ruling.write_text(f"> > *git_head*: <em>{auth.git_head}</em>\n"
                      f"- _manifest_sha256_: {auth.manifest_sha256}\n"
                      "<strong>__K0_V2_PRODUCTION_CENSUS__</strong> = `GO`\n")
    auth = replace(auth, tier1_report_sha256=sha256(report.read_bytes()).hexdigest(),
                   tier2_ruling_sha256=sha256(ruling.read_bytes()).hexdigest())
    path = tmp_path / "release.json"
    path.write_text(json.dumps(asdict(auth)))
    assert v2_manifest.verify_release_authorization(
        path, auth.git_head, auth.manifest_sha256, auth.tier1_report_sha256)


def test_release_link_destinations_and_definitions_are_not_directives():
    expected = dict(git_head="e"*40, K0_V2_PRODUCTION_CENSUS="GO")
    text = (f"> 1. [git_head][head]: {expected['git_head']}\n"
            "### [**K0_V2_PRODUCTION_CENSUS**](https://example.com/a(b)) = GO\n"
            "\n[head]: https://example.com/head\n")
    v2_manifest._require_directives(text, expected, {"K0_V2_PRODUCTION_CENSUS"}, {"git_head"})
    with pytest.raises(ValueError, match="missing release"):
        v2_manifest._require_directives("[git_head]: " + expected["git_head"] + "\n"
                                        "K0_V2_PRODUCTION_CENSUS = GO\n", expected,
                                        {"K0_V2_PRODUCTION_CENSUS"}, {"git_head"})


@pytest.mark.parametrize("go", ['<span class="verdict">GO</span>', '[GO](url "review")'])
def test_release_accepts_clean_commonmark_documents(tmp_path, go):
    auth = _authorization(tmp_path, "e"*40, "f"*64)
    report, ruling = Path(auth.tier1_report_path), Path(auth.tier2_ruling_path)
    commit = f"https://github.com/example/project/commit/{auth.git_head}"
    report.write_text(
        f"# Review of [commit]({commit})\n\n> **git_head**: [`{auth.git_head}`]({commit})\n\n"
        "Earlier review recorded PREVIOUS_P0_COUNT = 1.\n\n"
        "| Check | Result |\n| --- | --- |\n| Prior | `PREVIOUS_P0_COUNT = 1` |\n| Audit | `P0_COUNT = 0` |\n\n"
        '<!-- P0_COUNT: 1 -->\n\n[P0_COUNT](#audit) = [0](url "review")\n'
        "*P1_COUNT* = 0\n__P2_COUNT__ = 0\nVERDICT = APPROVE_FOR_TIER2_TURN6\n")
    ruling.write_text(
        f"## Decision\n\n- git_head = `{auth.git_head}`\n- manifest_sha256: {auth.manifest_sha256}\n\n"
        '[Review file](review.md "K0_V2_PRODUCTION_CENSUS: HOLD")\n\n'
        f"K0_V2_PRODUCTION_CENSUS = {go}\n\n"
        "```text\nP0_COUNT = 0\nP1_COUNT = 0\nP2_COUNT = 0\n```\n")
    auth = replace(auth, tier1_report_sha256=sha256(report.read_bytes()).hexdigest(),
                   tier2_ruling_sha256=sha256(ruling.read_bytes()).hexdigest())
    path = tmp_path / "release.json"
    path.write_text(json.dumps(asdict(auth)))
    assert v2_manifest.verify_release_authorization(
        path, auth.git_head, auth.manifest_sha256, auth.tier1_report_sha256)


@pytest.mark.parametrize("binding", [
    "git_head = **{}**", "git_head = *{}*", "git_head: `{}`", "git_head = <span>{}</span>",
])
def test_release_preserves_partial_hash_emphasis_and_longer_identifiers(tmp_path, binding):
    head = "460575f12951130d5aaf571df082e80d113342de"
    auth = _authorization(tmp_path, head, "f"*64)
    report, ruling = Path(auth.tier1_report_path), Path(auth.tier2_ruling_path)
    commit = binding.format(head[:7]) + head[7:]
    text = report.read_text().replace(f"git_head = {head}", commit)
    history = ("\nPREVIOUS_P0_COUNT = 1\n_PREVIOUS_P0_COUNT_ = 1\n\n"
               "<pre>LABEL<code>PREVIOUS_P0_**COUNT** = 1</code></pre>\n"
               "<pre>LABEL<code>PREVIOUS_P0____COUNT___ = 1</code></pre>\n"
               "<pre>LABEL<code>_PREVIOUS_P0_COUNT_ = 1</code></pre>\n\n")
    report.write_text(text + history + "**PREVIOUS_P0_COUNT = 1**\n"
                      "`PREVIOUS_P0_COUNT = 1`\n[PREVIOUS_P0_COUNT = 1](url)\n"
                      "\n```text\nPREVIOUS_P0_COUNT = 1\nP0_COUNT = 0\n```\n")
    ruling.write_text(ruling.read_text().replace(f"git_head = {head}", commit) + history +
                      '\n<pre>LABEL<kbd>PREVIOUS_K0_V2_***PRODUCTION_CENSUS*** = HOLD</kbd></pre>\n'
                      '<span hidden>K0_V2_PRODUCTION_CENSUS = HOLD</span>\n')
    auth = replace(auth, tier1_report_sha256=sha256(report.read_bytes()).hexdigest(),
                   tier2_ruling_sha256=sha256(ruling.read_bytes()).hexdigest())
    path = tmp_path / "release.json"
    path.write_text(json.dumps(asdict(auth)))
    assert v2_manifest.verify_release_authorization(
        path, auth.git_head, auth.manifest_sha256, auth.tier1_report_sha256)


def test_commonmark_visible_text_preserves_code_and_block_boundaries():
    text = ("# Status\n\n> [P0_COUNT][ref]: 1\n\n[ref]: https://example.org/a(b(c))\n\n"
            "<div>a<br>b</div><div>c</div>\n\n"
            "```text\n**P0_COUNT**\n\n  &lowbar;\n```\n\n    one\n    two\n")
    assert v2_manifest._render_commonmark_visible_lines(text) == [
        "Status", "P0_COUNT: 1", "a", "b", "c", "**P0_COUNT**", "", "  &lowbar;", "one", "two"]
    raw = "<pre>LABEL<code>P0_COUNT</code>: 1</pre>"
    _, visible, boundaries = v2_manifest._render_commonmark_visible(raw)
    assert visible == "LABELP0_COUNT: 1\n"
    assert boundaries == {len("LABEL"), len("LABELP0_COUNT")}
    fenced = "```text\nPREVIOUS_P0_COUNT = 1\n```"
    _, visible, boundaries = v2_manifest._render_commonmark_visible(fenced)
    assert visible == "PREVIOUS_P0_COUNT = 1\n"
    assert boundaries == {0, len(visible)}


def test_commonmark_inline_offsets_follow_visible_characters():
    text = ('α&amp;B<!-- -->C<custom-tag>D</custom-tag>E<img alt="FG">H\n\n'
            '<pre>I<code>J</code>K<span>L</span>M</pre>')
    lines, visible, boundaries = v2_manifest._render_commonmark_visible(text)
    assert lines == ["α&BCDEFGH", "IJKLM"]
    assert visible.splitlines() == lines
    assert boundaries == {visible.index(c) for c in "CDEFHJKLM"}
    for tag in ("dialog", "menu", "hgroup", "search", "center", "dir"):
        assert v2_manifest._render_commonmark_visible_lines(f"A<{tag}>B</{tag}>C") == ["A", "B", "C"]


def test_pre_depth_preserves_newlines_and_all_invisible_markup_boundaries():
    text = ("<pre>A<pre>B</pre>\nC<?pi?>D<!DOCTYPE html>E<!-- -->F<script>hidden</script>"
            "G<style>hidden</style>H<template>hidden</template>I<head>hidden</head>J</pre>")
    lines, visible, boundaries = v2_manifest._render_commonmark_visible(text)
    assert lines == ["A", "B", "", "CDEFGHIJ"]
    assert boundaries == {visible.index(c) for c in "DEFGHIJ"}


@pytest.mark.parametrize("literal", [
    "PREVIOUS_P0_**COUNT** = 1", "***P0_****COUNT*** = 1", "__P0___COUNT__ = 1",
    "___P0____C__O__UNT___ = 1",
])
def test_hidden_blocks_preserve_literal_markers_and_real_newlines(literal):
    split = literal.index("P0_") + 3
    text = f"<pre>LABEL<code>{literal[:split]}<div hidden>junk</div>{literal[split:]}</code>\nEND</pre>"
    lines, visible, boundaries = v2_manifest._render_commonmark_visible(text)
    assert lines == [f"LABEL{literal}", "END"]
    assert visible == f"LABEL{literal}\nEND\n"
    assert boundaries == {len("LABEL"), len("LABEL") + split, len("LABEL" + literal)}


def test_hidden_elements_only_mark_inline_boundaries():
    hidden = "<div hidden>junk</div>"
    for gap in (hidden, "<hr hidden>", "<br hidden>", '<section style="visibility:hidden">x</section>'):
        lines, visible, boundaries = v2_manifest._render_commonmark_visible(f"NOTE{gap}P0_COUNT = 1")
        assert lines == ["NOTEP0_COUNT = 1"]
        assert visible == "NOTEP0_COUNT = 1\n"
        assert boundaries == {4}
    assert v2_manifest._render_commonmark_visible_lines(f"<p>A</p>{hidden}<p>B</p>") == ["A", "B"]


@pytest.mark.parametrize("gap", ["<span hidden>junk</span>", "<div hidden>junk</div>"])
def test_hidden_markup_preserves_complete_assignments_and_contradictions(gap):
    text = f"<pre><code>P0_{gap}COUNT = 0</code></pre>"
    assert v2_manifest._render_commonmark_visible_lines(text) == ["P0_COUNT = 0"]
    v2_manifest._require_directives(text, {"P0_COUNT": "0"}, {"P0_COUNT"}, set())
    for directive in (f"P0_{gap}COUNT = 1", f"NOTE{gap}P0_COUNT = 1"):
        with pytest.raises(ValueError, match="^contradictory P0_COUNT$"):
            v2_manifest._require_directives(directive, {"P0_COUNT": "0"}, {"P0_COUNT"}, set())


def test_hidden_inline_content_preserves_only_the_visible_boundary():
    text = ('<pre>P0_<span hidden><span>nested</span>junk</span>COUNT = 1\n'
            'NOTE<img hidden alt="junk">P0_COUNT = 1</pre>')
    _, visible, boundaries = v2_manifest._render_commonmark_visible(text)
    assert visible == "P0_COUNT = 1\nNOTEP0_COUNT = 1\n"
    assert boundaries == {len("P0_"), len("P0_COUNT = 1\nNOTE")}


@pytest.mark.parametrize("literal, key, value", [
    ("P0_**COUNT**", "P0_COUNT", "0"),
    ("P0____COUNT___", "P0_COUNT", "0"),
    ("P0_<div hidden>junk</div>**COUNT**", "P0_COUNT", "0"),
    ("***K0_V2_***`PRODUCTION_CENSUS`", "K0_V2_PRODUCTION_CENSUS", "GO"),
])
def test_literal_emphasis_inside_pre_cannot_authorize_a_result(literal, key, value):
    text = f"<pre><code>{literal} = {value}</code></pre>"
    with pytest.raises(ValueError, match="missing release"):
        v2_manifest._require_directives(text, {key: value}, {key}, set())


def test_fuzzy_key_long_runs_and_failed_word_match_are_fast():
    def check(text):
        v2_manifest._require_directives(text, {"P0_COUNT": "0"}, {"P0_COUNT"}, set())

    run = "_" * 500
    check("P0_COUNT = 0\n\n<pre>P0_C_OUNT = 1\nP0****COUNT = 1</pre>")
    start = perf_counter()
    check(f"P0_COUNT = 0\n\n<pre>{run}P0_C{run}XUNT = 1</pre>")
    with pytest.raises(ValueError, match="contradictory P0_COUNT"):
        check(f"<pre>P0{run}COUNT___ = 1</pre>")
    assert perf_counter() - start < 0.05


def _synthetic_build_inputs(tmp_path, monkeypatch):
    panel, prior = v2_manifest, v2_manifest.prior
    labels = {f"{s}-{i}": s for s in ("D1", "D2", "Eval") for i in range(8)}
    abstract, rows = _abstract_allocations()
    ranks, modules = abstract["selected"], [f"F{i}" for i in range(5)]
    closure = {}
    a = dict(sources=abstract["sources"], selected=ranks, folds=ranks[::-1])
    for name, key in (("arena_a_parsers", "parser"), ("k0_admission", "admission"),
                      ("run_k0_2_arena_a", "runner")):
        path = Path(panel.__file__).with_name(name + ".py")
        closure[f"hegel_dual/stage0/{path.name}"] = a[key + "_sha256"] = sha256(path.read_bytes()).hexdigest()
    archive = tmp_path / "synthetic.zip"
    with ZipFile(archive, "w") as release:
        release.writestr("Synthetic.lean", "import Init")
    b = dict(archive=archive.name, archive_sha256=sha256(archive.read_bytes()).hexdigest(),
             selected=modules, folds=modules[::-1], details=[
                 dict(module=m, bundles=list(labels.items()),
                      challenge_receipts=[(c, f"proof-{m}-{c}") for c in labels]) for m in modules])
    monkeypatch.setattr(prior, "_git_snapshot", lambda clean: ("f"*40, closure))
    monkeypatch.setattr(panel, "INPUT_ROOT", tmp_path)
    monkeypatch.setattr(prior, "_screenings", lambda path: deepcopy((a, b)))
    monkeypatch.setattr(panel, "_exposed_m0_targets", lambda: [f"target{i}" for i in range(40)])
    pins = {}
    original_pin = prior._pinned

    def synthetic_pin(path, digest):
        pins[path.name] = digest
        return b"synthetic protocol" if path.suffix == ".md" else original_pin(path, digest)

    monkeypatch.setattr(prior, "_pinned", synthetic_pin)
    return a, b, rows, pins


def _write_synthetic_export(output, arena):
    panel = v2_manifest
    masks = {"7": {"R00": ["2016-01-19"]}, "8": {"14052": ["2010-10-23"]},
             "R1": {"C003": ["2014-01-08"]}}
    for rank in masks:
        source = arena["sources"][rank]
        source["assets"][0]["receipt"]["url"] = rank
        source.update(units=1, rows=1, splits={"Eval": {"rows": 1}})
    payload = panel._eligibility_payload(arena, masks, panel.prior._INPUTS[panel.prior._A])
    raw = panel.canonical_json(payload)
    path = output / panel.ELIGIBILITY_MASKS_FILE
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha256(raw).hexdigest()


@pytest.mark.parametrize(("rank", "unit", "replacement"), [
    ("7", "R00", "2016-01-18"), ("8", "14052", "2010-10-16"), ("R1", "C003", "2014-01-07"),
])
def test_rehashed_calendar_substitution_rejected_before_first_freeze(
        tmp_path, monkeypatch, rank, unit, replacement):
    panel = v2_manifest
    arena, *_ = _synthetic_build_inputs(tmp_path, monkeypatch)
    anchor = _write_synthetic_export(tmp_path, arena)
    arena["source_screening_sha256"] = panel.prior._INPUTS[panel.prior._A]
    path = tmp_path / panel.ELIGIBILITY_MASKS_FILE
    altered = panel.load_v2_eligibility_masks(path, arena, expected_masks_sha256=anchor)
    altered["masks"][rank][unit][0] = replacement
    altered["masks_sha256"] = panel._digest(altered["masks"])
    path.write_bytes(panel.canonical_json(altered))
    assert path.stat().st_mode & 0o777 == 0o600
    monkeypatch.setattr(census, "_row_identities", lambda *a, **kw: pytest.fail("unauthenticated replay"))
    with pytest.raises(ValueError, match="eligibility mask"):
        panel.load_v2_eligibility_masks(path, arena, expected_masks_sha256=anchor)
    with pytest.raises(ValueError, match="eligibility mask"):
        panel.freeze_v2_panel_manifest(tmp_path, expected_masks_sha256=anchor)
    assert not any((tmp_path / name).exists() for name in (panel.POWER_FILE, panel.MANIFEST_FILE))


def test_external_calendar_anchor_is_required_and_exact(tmp_path, monkeypatch):
    panel = v2_manifest
    arena, *_ = _synthetic_build_inputs(tmp_path, monkeypatch)
    anchor = _write_synthetic_export(tmp_path, arena)
    path = tmp_path / panel.ELIGIBILITY_MASKS_FILE
    for function, args in ((panel.load_v2_eligibility_masks, (path, arena)), (panel._build, (tmp_path,)),
                           (panel.freeze_v2_panel_manifest, (tmp_path,))):
        with pytest.raises(TypeError, match="expected_masks_sha256"):
            function(*args)
        for invalid in (None, anchor.encode(), anchor[:-1], anchor.upper(), anchor + "\n", "g"*64):
            with pytest.raises(ValueError, match="eligibility mask"):
                function(*args, expected_masks_sha256=invalid)


def test_pre_randomization_commitment_binds_realized_assignments(tmp_path, monkeypatch):
    panel = v2_manifest
    a, _, rows, _ = _synthetic_build_inputs(tmp_path, monkeypatch)
    anchor = _write_synthetic_export(tmp_path, a)

    def identities(root, arena, *, lag_predecessors):
        for r in rows:
            if r[0] in {"6", "7", "R1"} and r[-1]:
                lag_predecessors[r] = (*r[:-1], r[-1]-1)
            yield r

    monkeypatch.setattr(census, "_row_identities", identities)
    first = panel._build(tmp_path, expected_masks_sha256=anchor, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    rows = [(rank, split, client, "new-" + unit, i) for rank, split, client, unit, i in rows]
    second = panel._build(tmp_path, expected_masks_sha256=anchor, randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    assert first["arena_a"] == second["arena_a"] and first["arena_b"] == second["arena_b"]
    assert first["evidence_views"] != second["evidence_views"]
    for x, y in zip(first["power_audit"]["cases"], second["power_audit"]["cases"], strict=True):
        assert x["block_ids"] != y["block_ids"] and x["commitment_digest"] != y["commitment_digest"]
    assert first["pre_randomization_commitment_sha256"] != second["pre_randomization_commitment_sha256"]


def test_duplicate_parser_identity_rejected_before_entropy_draw(tmp_path, monkeypatch):
    panel = v2_manifest
    a, _, rows, _ = _synthetic_build_inputs(tmp_path, monkeypatch)
    anchor = _write_synthetic_export(tmp_path, a)
    monkeypatch.setattr(census, "_row_identities", lambda *args, **kwargs: [*rows, rows[0]])
    monkeypatch.setattr(panel.secrets, "token_hex", lambda n: pytest.fail("premature entropy draw"))
    with pytest.raises(ValueError, match="repeated parser row"):
        panel._build(tmp_path, expected_masks_sha256=anchor)


def test_v2_manifest_carries_exact_assignments_and_rejects_rehashed_changes(tmp_path, monkeypatch):
    panel, prior = v2_manifest, v2_manifest.prior
    a, b, rows, pins = _synthetic_build_inputs(tmp_path, monkeypatch)
    expected_a, expected_b = deepcopy((a, b))
    prior._assign("A", expected_a)
    prior._assign("B", expected_b)

    events = []

    def identities(root, arena, *, lag_predecessors):
        lag_predecessors.update({r: (*r[:-1], r[-1]-1) for r in rows if r[0] in {"6", "7", "R1"}})
        yield from rows
        events.append("archives")

    def draw(n):
        assert n == 32 and events == ["archives"]
        events.append("entropy")
        return _SYNTHETIC_ENTROPY

    monkeypatch.setattr(census, "_row_identities", identities)
    output = tmp_path / "frozen"
    output.mkdir()
    anchor = _write_synthetic_export(output, a)
    monkeypatch.setattr(panel.secrets, "token_hex", draw)
    frozen = panel.freeze_v2_panel_manifest(output, expected_masks_sha256=anchor)
    assert events == ["archives", "entropy"]
    for artifact in (frozen, frozen["power_audit"]):
        assert artifact["randomization_mode"] == "INDEPENDENT_ENTROPY_COMMITTED"
        assert artifact["randomization_entropy_hex"] == _SYNTHETIC_ENTROPY
    assert frozen["power_audit"]["inferential_finite_population_allowed"] is True
    assert len(frozen["pre_randomization_commitment_sha256"]) == 64
    assert frozen["eligibility_masks_file_sha256"] == frozen["eligibility_masks_sha256"] == anchor
    assert pins["HEGEL_DUAL_STAGE0_K0_V2_0.md"] == panel.SPEC_SHA256
    spec = prior._REPO / "docs/architecture/HEGEL_DUAL_STAGE0_K0_V2_0.md"
    assert panel.SPEC_SHA256 == sha256(spec.read_bytes()).hexdigest()
    assert frozen["inputs_sha256"] == prior._INPUTS
    assert frozen["one_shot_lock"] == panel.LOCK_FILE and frozen["protocol_version"] == "v2.0"
    for arena, expected in (("arena_a", expected_a), ("arena_b", expected_b)):
        for field in ("base_bundles", "unmodified", "transition_clients", "outer_folds",
                      "impossible_twins", "resolvable_twins"):
            assert frozen[arena][field] == expected[field]
    assert frozen == panel.verify_v2_panel_manifest(output)
    assert events == ["archives", "entropy", "archives"]
    supplied_root = tmp_path / "supplied"
    supplied_root.mkdir()
    assert _write_synthetic_export(supplied_root, a) == anchor
    supplied = panel.freeze_v2_panel_manifest(supplied_root, expected_masks_sha256=anchor,
                                              randomization_entropy_hex="c"*64)
    assert supplied == panel.verify_v2_panel_manifest(supplied_root)
    assert supplied["pre_randomization_commitment_sha256"] == frozen["pre_randomization_commitment_sha256"]
    for x, y in zip(frozen["power_audit"]["cases"], supplied["power_audit"]["cases"], strict=True):
        assert x["block_ids"] == y["block_ids"] and x["checks"] == y["checks"]
        assert x["rng_tape"] != y["rng_tape"]
        assert x["finite_population"]["rng_tape"] != y["finite_population"]["rng_tape"]
    for change in ({"randomization_mode": "DETERMINISTIC_DESCRIPTIVE"},
                   {"randomization_entropy_hex": None}, {"randomization_entropy_hex": "F"*64},
                   {"randomization_entropy_hex": "d"*64}):
        changed = {**frozen, **change}
        changed.pop("manifest_sha256")
        changed["manifest_sha256"] = panel._digest(changed)
        (output / panel.MANIFEST_FILE).write_bytes(panel.canonical_json(changed))
        with pytest.raises(ValueError, match="randomization|mismatch"):
            panel.verify_v2_panel_manifest(output)
    (output / panel.MANIFEST_FILE).write_bytes(panel.canonical_json(frozen))
    power_file = output / panel.POWER_FILE
    power_bytes = power_file.read_bytes()
    power_file.write_bytes(power_bytes + b"\n")
    with pytest.raises(ValueError, match="mismatch"):
        panel.verify_v2_panel_manifest(output)
    power_file.write_bytes(power_bytes)
    with pytest.raises(FileExistsError):
        panel.freeze_v2_panel_manifest(output, expected_masks_sha256=anchor)
    masks_path = output / panel.ELIGIBILITY_MASKS_FILE
    raw = masks_path.read_bytes()
    altered = json.loads(raw)
    altered["masks"]["7"]["R00"][0] = "2016-01-18"
    altered["masks_sha256"] = panel._digest(altered["masks"])
    masks_path.write_bytes(panel.canonical_json(altered))
    with pytest.raises(ValueError, match="eligibility mask"):
        panel.verify_v2_panel_manifest(output)
    masks_path.write_bytes(raw)
    for field in ("eligibility_masks_file_sha256", "eligibility_masks_sha256"):
        changed = {**frozen, field: "0"*64}
        changed.pop("manifest_sha256")
        changed["manifest_sha256"] = panel._digest(changed)
        (output / panel.MANIFEST_FILE).write_bytes(panel.canonical_json(changed))
        with pytest.raises(ValueError, match="eligibility mask|mismatch"):
            panel.verify_v2_panel_manifest(output)
    frozen["arena_a"]["base_bundles"][0]["client"] = "other"
    frozen.pop("manifest_sha256")
    frozen["manifest_sha256"] = panel._digest(frozen)
    (output / panel.MANIFEST_FILE).write_bytes(panel.canonical_json(frozen))
    with pytest.raises(ValueError, match="mismatch"):
        panel.verify_v2_panel_manifest(output)


def _incidence(group, i, *, stream="intervened", ladder=None, rule="R"):
    return dict(source_origin=inspector._Origin(group, "D1", "x", stream, f"{group}-x"),
                target_origin=inspector._Origin(group, "D1", "y", stream, f"{group}-y"),
                source_semantic_key=f"a{i}", target_semantic_key=f"b{i}",
                demand_ladder_key=ladder or f"L{i}", rule_kind=rule,
                derivation_trace=("source", "target"), source_settled_seq=2*i,
                target_lookup_seq=2*i+1, witness_digest=f"w{i}")


def _ledger(incidences, transitions=1):
    ledger = census.DualLedgerAccumulator()
    for row in incidences:
        ledger.add(**row)
    return ledger, ledger.finalize(transitions)


def test_ledger_reversal_unmodified_provenance_and_bridged_ladders():
    rows = [_incidence("A", 0), _incidence("C", 0, stream="unmodified"),
            _incidence("B", 0, stream="unmodified"), _incidence("D", 1, rule="Q"),
            _incidence("E", 2, ladder="L0"), _incidence("F", 3),
            _incidence("D", 2, ladder="L3")]
    ledger, totals = _ledger(rows)
    reverse, reverse_totals = _ledger(reversed(rows))
    assert totals == reverse_totals
    assert ledger.semantic_ledger == reverse.semantic_ledger
    assert ledger.secondary_ladders == reverse.secondary_ladders
    assert len(ledger.origin_ledger) == totals["verified_incidences"] == len(rows)
    assert totals["opportunities_total"] == totals["distinct_groups"] == 2
    assert totals["secondary_ladder_variants"] == 2
    assert totals["unmodified_opportunities"] == totals["unmodified_groups"] == 1
    assert totals["per_rule_kind"] == {"R": 1, "Q": 1}
    assert {r["group"] for r in ledger.semantic_ledger.values()} == {"B", "D"}
    assert ledger.finalize(1) == totals


def test_real_model_ladder_and_duplicate_group_never_mint_credit():
    rows = []
    for n in range(1, 13):
        a = _model_claim("CONVEX", tolerance=Fraction(1, n), guard=(0, n))
        b = replace(a, model_family="AFFINE")
        row = _incidence(str(n), n, ladder=models.demand_ladder_key(a, b, "R"))
        row.update(source_semantic_key=models.model_class_claim_id(a),
                   target_semantic_key=models.model_class_claim_id(b))
        rows.append(row)
    _, totals = _ledger(rows + rows)
    assert totals["opportunities_total"] == totals["distinct_groups"] == 1
    assert totals["secondary_ladder_variants"] == 11
    assert not census._passes_v2(totals)


@pytest.mark.parametrize("target", [1, 2, True, -1])
def test_ledger_rejects_reversed_or_invalid_knowledge_order(target):
    ledger = census.DualLedgerAccumulator()
    with pytest.raises(ValueError, match="before"):
        ledger.add(**dict(_incidence("A", 1), target_lookup_seq=target))
    assert not ledger.origin_ledger


@pytest.mark.parametrize("change", [dict(split="D2"), dict(client="x"), dict(group="B"),
                                    dict(stream_kind="reserved"), dict(bundle_id="A-x")])
def test_invalid_ledger_scope_never_counts(change):
    row = _incidence("A", 1)
    row["target_origin"] = replace(row["target_origin"], **change)
    with pytest.raises(ValueError):
        _ledger([row])


def _gate(pass_gate, run=None):
    ledger, totals = _ledger([_incidence(str(i % 3), i, stream="unmodified" if i < 2 else "intervened")
                    for i in range(10 if pass_gate else 9)])
    if run is not None:
        run.ledgers[run.phase] = ledger
    return totals


@pytest.mark.parametrize("field", ["opportunities_total", "distinct_groups", "unmodified_opportunities",
                                   "transition_candidates"])
def test_each_gate_minimum_required(field):
    totals = _gate(True)
    assert census._passes_v2(totals)
    totals[field] -= 1
    assert not census._passes_v2(totals)


def _release(tmp_path, monkeypatch, *, digest="a"*64):
    root = tmp_path / "out"
    root.mkdir()
    custody = tmp_path / "custody"
    auth = tmp_path / "release.json"
    release = _authorization(tmp_path, "f"*40, digest)
    auth.write_text(json.dumps(asdict(release)))
    manifest = dict(protocol_version=release.protocol_version, manifest_sha256=digest,
                    git_head=release.git_head, power_audit={"verdict": "PASS"})
    monkeypatch.setattr(census, "_ROOT", root)
    monkeypatch.setattr(v2_manifest, "verify_v2_panel_manifest", lambda _: manifest)
    empty = census._Plan((), (), ())
    monkeypatch.setattr(census, "_prepare_plans", lambda _: nullcontext((empty, empty, None)))
    return manifest, dict(root=root, authorization_path=auth, custody_dir=custody,
                          tier1_report_sha256=release.tier1_report_sha256)


def _slot(kwargs):
    return kwargs["custody_dir"] / "v2.0" / census.LOCK_FILE


def _events(kwargs):
    log = (kwargs["root"] / census.AUDITOR_FILE).read_bytes()
    report = json.loads((kwargs["root"] / census.REPORT_FILE).read_bytes())
    assert sha256(log).hexdigest() == report["auditor_log_sha256"]
    events = list(map(json.loads, log.splitlines()))
    assert [e["sequence"] for e in events] == list(range(1, len(events)+1))
    return events


def test_formal_witness_search_cannot_enter_during_planning(tmp_path, monkeypatch):
    manifest, kwargs = _release(tmp_path, monkeypatch)
    manifest["arena_a"] = dict(selected=[])
    empty = census._Plan((), (), ())

    def prepare(run):
        assert run.phase == "PLANNING"
        with pytest.raises(ValueError, match="committed plans"):
            census._evaluate_b(run, empty, None)
        return nullcontext((empty, empty, None))

    monkeypatch.setattr(census, "_prepare_plans", prepare)
    assert census.run_v2_one_shot_census(**kwargs)["b_status"] == "COMPLETED"


@pytest.mark.parametrize(("a", "b", "expected"), [
    (True, True, "CENSUS_PASS"), (True, False, "HOLD"),
    (False, True, "HOLD"), (False, False, "HOLD"),
])
def test_dual_arena_truth_table_and_durable_precommit(tmp_path, monkeypatch, a, b, expected):
    _, kwargs = _release(tmp_path, monkeypatch)
    calls, syncs = [], []
    fsync = os.fsync

    def measure(fd):
        fsync(fd)
        log = kwargs["root"] / census.AUDITOR_FILE
        if log.is_file() and os.path.samestat(os.fstat(fd), log.stat()):
            syncs.append([json.loads(line)["record_type"] for line in log.read_bytes().splitlines()])

    def first(run, plan):
        calls.append("A")
        assert syncs[-1] == ["reservation", "inventory", "pair_plan", "inventory", "pair_plan"]
        assert _slot(kwargs).is_file()
        return _gate(a, run), {"counts_toward_k0_minima": False}

    def second(run, plan, session):
        calls.append("B")
        return _gate(b, run)

    monkeypatch.setattr(os, "fsync", measure)
    monkeypatch.setattr(census, "_evaluate_a", first)
    monkeypatch.setattr(census, "_evaluate_b", second)
    report = census.run_v2_one_shot_census(**kwargs)
    assert report["verdict"] == expected and calls == ["A", "B"]
    assert report["a_status"] == report["b_status"] == "COMPLETED"
    assert report["arena_a"] == _gate(a) and report["arena_b"] == _gate(b)
    assert [e["arena"] for e in _events(kwargs) if e["record_type"] == "pair_plan"] == ["arena_a", "arena_b"]
    assert _slot(kwargs).stat().st_mode & 0o777 == 0o600
    marker = json.loads(_slot(kwargs).read_bytes())
    assert marker["authorization_sha256"] == sha256(kwargs["authorization_path"].read_bytes()).hexdigest()
    assert marker["tier1_report_sha256"] == kwargs["tier1_report_sha256"]
    assert census.run_v2_one_shot_census(**kwargs)["reason"] == "ONE_SHOT_ALREADY_EXECUTED"
    assert calls == ["A", "B"]


@pytest.mark.parametrize("which", ["A", "B"])
def test_integrity_fault_preserves_partial_private_evidence_and_consumes_version(tmp_path, monkeypatch, which):
    _, kwargs = _release(tmp_path, monkeypatch)

    def abort(run, *_):
        run.write("partial_private_record", proof="unreleased")
        if which == "A":
            raise KeyboardInterrupt
        raise RuntimeError("infrastructure")

    monkeypatch.setattr(census, "_evaluate_a", abort if which == "A" else lambda run, *_: (_gate(True, run), {}))
    monkeypatch.setattr(census, "_evaluate_b", abort)
    report = census.run_v2_one_shot_census(**kwargs)
    assert report["verdict"] == "HOLD" and report["reason"] == "CENSUS_ABORTED"
    assert report["a_status"] == ("UNSCORED" if which == "A" else "COMPLETED")
    assert report["b_status"] == "UNSCORED" and "arena_b" not in report
    assert "unreleased" not in json.dumps(report)
    assert report.keys() == {"manifest_sha256", "verdict", "reason", "a_status", "b_status",
                             "auditor_log_sha256"}
    assert json.loads((kwargs["root"] / census.REPORT_FILE).read_bytes()) == report
    assert (kwargs["root"] / census.AUDITOR_FILE).stat().st_mode & 0o777 == 0o600
    assert [r["record_type"] for r in _events(kwargs)][-2:] == ["partial_private_record", "abort"]
    assert _slot(kwargs).is_file()
    other = tmp_path / "new-worktree"
    other.mkdir()
    _, retry = _release(other, monkeypatch, digest="b"*64)
    retry["custody_dir"] = kwargs["custody_dir"]
    assert census.run_v2_one_shot_census(**retry)["reason"] == "ONE_SHOT_ALREADY_EXECUTED"
    assert not list(retry["root"].iterdir())
    assert json.loads(_slot(kwargs).read_text())["manifest_sha256"] == "a"*64


def test_missing_and_invalid_authorization_power_and_root_never_consume(tmp_path, monkeypatch):
    manifest, kwargs = _release(tmp_path, monkeypatch)
    for changes in [dict(authorization_path=None), dict(authorization_path=tmp_path / "absent"),
                    dict(tier1_report_sha256=None), dict(tier1_report_sha256="1"*64)]:
        result = census.run_v2_one_shot_census(**dict(kwargs, **changes))
        assert result == dict(verdict="HOLD", reason="RELEASE_AUTHORIZATION_REQUIRED")
    assert census.run_v2_one_shot_census(**dict(kwargs, root=tmp_path))["reason"] == "UNTRUSTED_PANEL_DIRECTORY"
    manifest["power_audit"]["verdict"] = "HOLD"
    assert census.run_v2_one_shot_census(**kwargs)["reason"] == "POWER_PRE_GATE"
    kwargs["authorization_path"].write_text('{"tier1_p0": 1}')
    assert census.run_v2_one_shot_census(**kwargs)["reason"] == "RELEASE_AUTHORIZATION_REQUIRED"
    assert not _slot(kwargs).exists() and not list(kwargs["root"].iterdir())


def test_forged_pytest_environment_cannot_redirect_custody(tmp_path):
    script = """
from pathlib import Path
import pytest
from hegel_dual.stage0 import k0_v2_census as census
try:
    census.run_v2_one_shot_census(Path.cwd(), custody_dir=Path.cwd() / 'role')
except ValueError as exc:
    assert 'pytest' in str(exc)
else:
    raise AssertionError('accepted forged session')
"""
    env = dict(os.environ, PYTHONPATH=str(Path(census.__file__).resolve().parents[2]),
               PYTEST_CURRENT_TEST="synthetic::fake (call)")
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, check=True)
    assert not list(tmp_path.iterdir())


def test_two_process_race_has_exactly_one_durable_winner(tmp_path, monkeypatch):
    _, kwargs = _release(tmp_path, monkeypatch)
    ctx = multiprocessing.get_context("fork")
    barrier, queue = ctx.Barrier(2), ctx.Queue()
    monkeypatch.setattr(census, "_evaluate_a", lambda run, *_: (_gate(True, run), {}))
    monkeypatch.setattr(census, "_evaluate_b", lambda run, *_: _gate(True, run))

    def attempt():
        barrier.wait(timeout=10)
        queue.put(census.run_v2_one_shot_census(**kwargs))

    children = [ctx.Process(target=attempt) for _ in range(2)]
    for child in children:
        child.start()
    try:
        results = [queue.get(timeout=20) for _ in children]
        assert sum(r["verdict"] == "CENSUS_PASS" for r in results) == 1
        assert sum(r.get("reason") == "ONE_SHOT_ALREADY_EXECUTED" for r in results) == 1
        assert _slot(kwargs).is_file() and _events(kwargs)
    finally:
        for child in children:
            child.join(timeout=20)
            if child.is_alive():
                child.kill()
                child.join()
            assert child.exitcode == 0
        queue.close()
        queue.join_thread()


_B_IMPORTS = ("Batteries.Data.List.Basic",)
_B_MODULE = "Batteries.Data.List.Perm"


@pytest.fixture(scope="module")
def v2_kernel(tmp_path_factory):
    name = "batteries-v4.35.0.zip"
    archive = tmp_path_factory.mktemp("v2-basic") / name
    source = Path(inspector.__file__).resolve().parents[2] / "workflow/stage0_k0/raw_cache/arena_b" / name
    shutil.copyfile(source, archive)
    with formal.v2_batteries_session(archive) as session:
        yield session


def test_v2_pinned_batteries_type_compatibility_only(v2_kernel, monkeypatch):
    prior = v2_manifest.prior
    screening = json.loads(prior._pinned(v2_manifest.INPUT_ROOT / prior._B, prior._INPUTS[prior._B]))
    assert screening["archive_sha256"] == formal_maps.BATTERIES_SHA256
    details = screening["details"]
    checked = {}
    authenticate = formal._authenticated

    def observe(theorem, session):
        valid = authenticate(theorem, session)
        checked[theorem.module, theorem.name] = (valid, session is v2_kernel)
        return valid

    def forbidden(*args, **kwargs):
        pytest.fail("type-only replay entered planning or proof verification")

    monkeypatch.setattr(formal, "_authenticated", observe)
    monkeypatch.setattr(v2_kernel, "check", forbidden)
    for name in ("_derivations", "derive_authentic_subgoals", "formal_inventory", "plan_v2_formal_pairs",
                 "formal_transitions", "formal_counterexamples", "_v2_kernel_check"):
        monkeypatch.setattr(formal, name, forbidden)
    counts = formal.verify_v2_arena_b_type_compatibility(v2_kernel, details)
    assert counts == {"Batteries.Data.Vector.Lemmas": 17, "Batteries.Data.AssocList.Lemmas": 21,
                      "Batteries.Recycling.RBTree.Lemmas": 32, "Batteries.Data.Fin.Lemmas": 19,
                      "Batteries.Data.List.Perm": 24}
    assert len(checked) == sum(counts.values()) == 113
    for detail in details:
        for name, split in detail["bundles"]:
            module = detail["module"]
            private_scan = module == "Batteries.Data.Vector.Lemmas" and split == "Regression"
            assert checked[module, name] == (True, not private_scan)
    assert checked["Batteries.Data.AssocList.Lemmas", "Batteries.AssocList.toList_replace"] == (True, True)
    for name in ("Ordered.insert", "ins_eq_fill", "zoom_zoomed₁"):
        assert checked["Batteries.Recycling.RBTree.Lemmas", "RBTree.RBNode.Path." + name] == (True, True)


def test_v2_preflight_failure_leaves_slot_unconsumed(tmp_path, monkeypatch, v2_kernel, v2_synthetic_asts):
    manifest, kwargs = _release(tmp_path, monkeypatch)
    goal = v2_synthetic_asts["equal"]
    details = [dict(module=_B_MODULE, bundles=[(goal.name, "D1")])]
    manifest["arena_b"] = dict(archive=str(v2_kernel.archive), archive_sha256=formal_maps.BATTERIES_SHA256,
                               details=details)
    calls = []

    def inspect(session, roster, *, all_splits):
        assert session is v2_kernel and list(roster) == details and all_splits
        assert not _slot(kwargs).exists()
        calls.append("types")
        return {(_B_MODULE, goal.name): replace(goal, ast_digest="tampered")}

    monkeypatch.setattr(formal, "inspect_types", inspect)
    monkeypatch.setattr(census, "_prepare_plans", lambda *_: pytest.fail("unverified planning"))
    result = census.run_v2_one_shot_census(**kwargs)
    assert calls == ["types"] and result == dict(verdict="HOLD", reason="INVALID_PANEL")
    assert not _slot(kwargs).exists() and not list(kwargs["root"].iterdir())
    with pytest.raises(ValueError, match="theorem provenance mismatch"):
        formal.verify_v2_arena_b_type_compatibility(v2_kernel, details)


def test_v2_proper_imports_and_manifest_are_exact(tmp_path):
    assert census.enumerator_spec()["arena_b"]["imports"] == {
        family: list(modules) for family, modules in formal.V2_PROPER_IMPORTS.items()}
    assert formal.is_v2_proper_imports(("Init",))
    for imports in formal.V2_PROPER_IMPORT_SETS:
        assert formal.is_v2_proper_imports(imports)
        assert formal.is_v2_proper_imports(("Init", *imports))
        assert formal.is_v2_proper_imports((*imports, "Init"))
    for module in formal_maps.BATTERIES_IMPORTS:
        assert formal.is_v2_proper_imports((module,))
    assoc = formal.V2_PROPER_IMPORTS["Batteries.Data.AssocList.Lemmas"]
    for imports in ((), list(assoc), (None,), ([],), assoc[::-1], assoc * 2, ("Init", "Init", *assoc),
                    (*_B_IMPORTS, "Batteries.Data.Fin.Basic"), (*assoc, "Batteries.Data.Other.Basic"),
                    ("Batteries.Recycling.RBTree.Alter",), formal._VECTOR_REGRESSION_IMPORTS):
        assert not formal.is_v2_proper_imports(imports)
        with pytest.raises(ValueError, match="invalid proper imports"):
            formal._v2_prepare_family(None, tmp_path, imports)


@pytest.mark.parametrize("bad", [*formal.V2_PROPER_IMPORTS, "Batteries.Other.Lemmas", "Batteries.Other.Perm"])
def test_v2_solution_free_transitive_imports(tmp_path, bad):
    with pytest.raises(ValueError, match="solution module in proper import closure"):
        formal._v2_prepare_family(None, tmp_path, (bad,))
    with ZipFile(tmp_path / "closure.zip", "w") as release:
        release.writestr("batteries-4.35.0/Batteries/Data/List/Basic.lean", "public import Batteries.Nested")
        release.writestr("batteries-4.35.0/Batteries/Nested.lean", "  public meta import " + bad)
        with pytest.raises(ValueError, match="solution module in proper import closure"):
            formal._v2_prepare_family(release, tmp_path, _B_IMPORTS)


def test_v2_worker_quarantine_and_readiness(tmp_path, v2_kernel):
    v2_kernel.prepare()
    for imports in formal.V2_PROPER_IMPORT_SETS:
        assert v2_kernel._worker(("Init", *imports)) is v2_kernel._workers[imports]
        assert not v2_kernel.check(imports, "True = True", "propext Iff.rfl")
        root = tmp_path / imports[0]
        root.mkdir()
        build = formal._v2_prepare_family(v2_kernel._release, root, imports)
        assert (root / "Header.lean").read_text() == "prelude\nimport Init\n" + "".join(
            f"import {m}\n" for m in imports)
        script = (root / "Check.lean").read_text()
        assert "([] : List Name)" in script and "[TRUST]" not in script and script.endswith(formal_maps._CHECKER)
        files = list((root / "Batteries").rglob("*.lean"))
        assert all(p.stem not in {"Lemmas", "Perm"} for p in files)
        assert all(build.count(f" {p.relative_to(root)} >&2") == 1 for p in files)
    fin = formal.V2_PROPER_IMPORTS["Batteries.Data.Fin.Lemmas"]
    bound = "∀ {m n : Nat} (i : Fin m) (j : Fin n), (Fin.mkDivMod i j).val = n * i.val + j.val"
    assert v2_kernel.check(fin, bound, "by intros; rfl")
    vector = formal.V2_PROPER_IMPORTS["Batteries.Data.Vector.Lemmas"]
    for imports, name in ((fin, "Nat.mul_add_lt_mul_of_lt_of_lt"), (vector, "Array.scanlM.loop")):
        assert v2_kernel.canonical(imports, f"@Eq _ (@{name}) (@{name})") is None


@pytest.fixture(scope="module")
def v2_synthetic_asts(v2_kernel):
    # Typecheck in a fresh synthetic module under bwrap. The inspector
    # transmits no proof values to the planner or to the proper-import worker.
    decls = """
theorem boolGoal (x : Bool) (h : x = true) : x = true := h
theorem iffGoal (x : Nat) : x = 0 ↔ x = 0 := Iff.rfl
theorem equal (x : Nat) (h : x = 3) : x = 3 := h
theorem otherEqual (x : Nat) (h : x = 3) : x = 3 := h
theorem lower (x : Nat) (h : x ≤ 3) : x ≤ 3 := h
theorem guarded (x : Nat) (h : x = 3) (_ : x < 5) : x = 3 := h
theorem redundant (x : Nat) (h : x = 3 ∧ x ≤ 3) : x = 3 ∧ x ≤ 3 := h
theorem leftPair (x : Nat) (h : x = 3 ∧ x ≤ 2) : x = 3 ∧ x ≤ 2 := h
theorem rightPair (x : Nat) (h : 4 ≤ x ∧ x = 3) : 4 ≤ x ∧ x = 3 := h
theorem wrapped (x y : Nat) (h : x = y) : Nat.pred x = Nat.pred y := congrArg Nat.pred h
theorem vectorThree (v : Vector Nat 3) (h : v.get 1 = 2) : v.get 1 = 2 := h
theorem trivialIdentity (x : Nat) : x = x := rfl
theorem allEqual (x y : Nat) (h : x = y) : x = y := h
theorem atZero (x : Nat) (h : x = 0) : x = 0 := h
theorem zeroUpper (x : Nat) (h : x ≤ 0) : x ≤ 0 := h
theorem atIndex (v : Vector Nat 2) (h : v.get 1 = 1) : v.get 1 = 1 := h
theorem asList (v : Vector Nat 2) (h : v.toList = [0,1]) : v.toList = [0,1] := h
theorem permGoal (x y : List Nat) (h : x.Perm y) : x.Perm y := h
theorem finGoal (x : Fin 3) (h : x.val = 1) : x.val = 1 := h
"""
    return _inspect_synthetic_declarations(decls)


def _inspect_synthetic_declarations(decls, *, module=_B_MODULE, build="", mounts=()):
    build += ("cat > Example.lean <<'LEAN'\n" + decls + "\nLEAN\n"
             "lean -j1 -o Example.olean Example.lean >&2\nlean -j1 --stdin\n")
    names = [line.split()[1] for line in decls.splitlines() if line.startswith("theorem ")]
    script = inspector._INSPECTOR + f"\n#eval inspect `Example {json.dumps(names)}\n"
    lean = formal_maps.lean
    rows = lean._run(("/bin/sh", "-ec", build), script, mounts=lean._TOOLS + mounts, timeout=40).require()
    return {name: formal._inspected_theorem(
                inspector._Theorem(name, module, "test", sha256(typ.encode()).hexdigest(), expr), typ)
            for _, _, _, name, typ, expr in map(json.loads, rows.splitlines())}


def _formal_demands(theorem, session):
    origin = inspector._Origin(theorem.module, "D1", theorem.name, "unmodified", theorem.name, "test")
    return tuple(formal.derive_authentic_subgoals(theorem, origin, session))


def test_v2_exact_replay_and_lossy_mutations(v2_kernel, v2_synthetic_asts):
    all_rules = set()
    for name, goal in v2_synthetic_asts.items():
        demands = _formal_demands(goal, v2_kernel)
        all_rules.update(d.trace.rule for d in demands)
        for d in demands:
            assert formal.validate_client_demand(goal, d.trace, d.claim)
            assert formal.validate_semantic_fidelity(goal, d.trace, d.claim)
            assert not formal.validate_client_demand(goal, replace(d.trace, ast_path=(999,)), d.claim)
            assert not formal.validate_client_demand(goal, replace(d.trace, original_type_digest=""), d.claim)
        if name in ("atIndex", "asList", "permGoal"):
            trace = next(d.trace for d in demands if d.trace.rule == "DROP_HYP")
            invented = "∀ (x y : List Nat), x.length ≤ y.length"
            assert not formal.validate_client_demand(goal, trace, invented)
            assert not formal.validate_semantic_fidelity(
                goal, trace, "∀ (v : Vector Nat 2), v.toList.headD 0 = 1")
            assert not formal.validate_semantic_fidelity(
                goal, trace, "∀ (v : Vector Nat 2), List.length v.toList = 2")
    assert all_rules == {"SPECIALIZE_GOAL", "DROP_HYP", "GENERALIZE_TERM", "STRENGTHEN_EQ_OF_LE",
                         "DROP_CONGRUENCE_WRAPPER", "SPLIT_CONJ_OR_IFF"}


@pytest.fixture(scope="module")
def v2_planned_pairs(v2_kernel, v2_synthetic_asts):
    inventory = tuple(d for goal in v2_synthetic_asts.values() for d in _formal_demands(goal, v2_kernel)
                      if d.trace.rule == "DROP_HYP")
    pairs = formal.plan_v2_formal_pairs(inventory, v2_kernel)
    assert pairs == formal.plan_v2_formal_pairs(reversed(inventory), v2_kernel)
    return pairs


@pytest.mark.parametrize("rule", formal_maps.BATTERIES_RULES)
def test_v2_constructive_planner_all_six(rule, v2_planned_pairs, v2_kernel):
    pair = next(p for p in v2_planned_pairs if p.rule == rule)
    assert pair.source.origin.client != pair.target.origin.client
    assert formal.verify_structural_properness(pair.mapping, v2_kernel) == (True, "PROPER")
    assert not formal.verify_structural_properness(
        replace(pair.mapping, source=pair.mapping.target, target=pair.mapping.source), v2_kernel)[0]


@pytest.mark.parametrize(("kind", "src", "tgt", "proof"), [
    ("UNIV_SPECIALIZE", "Unit.unit = Unit.unit", "∀ (x : Unit), x = Unit.unit", "fun hB => hB Unit.unit"),
    ("GUARD_DROP", "∀ (x : Nat), x < 0 → x = 1", "∀ (x : Nat), x = 1", "fun hB x _ => hB x"),
    ("UNIV_SPECIALIZE", "(Fin.last 0).val = 3", "∀ (x : Fin 1), x.val = 3",
     "fun hB => hB (Fin.last 0)"),
    ("UNIV_SPECIALIZE", "0 = 3", "∀ (x : Nat), 0 = 3", "fun hB => hB 0"),
    ("GUARD_DROP", "∀ (x : Nat), True → x = 3", "∀ (x : Nat), x = 3", "fun hB x _ => hB x"),
    ("GUARD_DROP", "∀ (x : Nat), False → x = 3", "∀ (x : Nat), x = 3", "fun hB x _ => hB x"),
    ("GUARD_DROP", "∀ (x : Nat), (@Eq Nat x 3) → x = 3", "∀ (x : Nat), x = 3", "fun hB x _ => hB x"),
    ("GUARD_DROP", "∀ (x : Nat), x = x → x = 3", "∀ (x : Nat), x = 3", "fun hB x _ => hB x"),
    ("CONJ_PROJ_LEFT", "1 = 3", "1 = 3 ∧ True", "fun hB => And.left hB"),
    ("CONJ_PROJ_RIGHT", "1 = 3", "1 = 3 ∧ 1 = 3", "fun hB => And.right hB"),
    ("EQ_TO_LE", "∀ (x : Nat), x ≤ x", "∀ (x : Nat), x = x", "fun hB x => Nat.le_of_eq (hB x)"),
    ("EQ_TO_LE", "∀ (x : Nat), x ≤ 0", "∀ (x : Nat), Nat.zero = x",
     "fun hB x => Nat.le_of_eq (Eq.symm (hB x))"),
    ("CONGR_ARG", "∀ (x : Nat), Nat.succ x = Nat.succ 3", "∀ (x : Nat), x = 3",
     "fun hB x => congrArg Nat.succ (hB x)"),
    ("CONGR_ARG", "∀ (x : Nat), x = 3", "∀ (x : Nat), x = 3",
     "fun hB x => congrArg (fun y => y) (hB x)"),
])
def test_v2_reversible_or_vacuous_schema_rejected(v2_kernel, kind, src, tgt, proof):
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, src, tgt, proof, kind)
    assert not formal.verify_structural_properness(mapping, v2_kernel)[0]


def test_v2_guard_rejects_supplied_witness_without_query(v2_kernel, monkeypatch):
    mapping = formal_maps.BatteriesPositiveMap(
        _B_IMPORTS, "∀ x : Nat, x < 5 → x = 3", "∀ x : Nat, x = 3", "fun hB x _ => hB x", "GUARD_DROP")
    monkeypatch.setattr(v2_kernel, "check", lambda *args, **kwargs: pytest.fail("guard proof query"))
    assert formal._proper_guard(mapping, v2_kernel, None)
    assert not formal._proper_guard(mapping, v2_kernel, "⟨5, by decide⟩")


@pytest.mark.parametrize(("module", "carrier", "wrapper"), [
    (_B_MODULE, "List Bool", "List.length"),
    ("Batteries.Data.AssocList.Lemmas", "Batteries.AssocList Nat Nat", "Batteries.AssocList.length"),
])
def test_v2_congruence_uses_the_abstract_input_carrier(v2_kernel, monkeypatch, module, carrier, wrapper):
    mapping = formal_maps.BatteriesPositiveMap(
        formal.V2_PROPER_IMPORTS[module], f"∀ x y : {carrier}, {wrapper} x = {wrapper} y",
        f"∀ x y : {carrier}, x = y", f"fun hB x y => congrArg {wrapper} (hB x y)", "CONGR_ARG")
    check, obligations = v2_kernel.check, []

    def observe(imports, statement, proof, *, positive=False):
        if not positive:
            obligations.append(statement)
        return check(imports, statement, proof, positive=positive)

    monkeypatch.setattr(v2_kernel, "check", observe)
    assert formal.verify_structural_properness(mapping, v2_kernel) == (True, "PROPER")
    assert obligations == [f"∃ (u v : {carrier}), u ≠ v ∧ {wrapper} u = {wrapper} v"]


def test_v2_receipt_binds_both_origins_and_liveness(v2_planned_pairs, v2_kernel):
    pair = next(p for p in v2_planned_pairs if p.rule == "EQ_TO_LE")
    context = formal.formal_context(pair, "manifest")
    for proof in formal.formal_counterexamples(pair.source):
        denial = formal.v2_batteries_source_refutation(
            pair.mapping.imports, pair.source.claim, proof, context, v2_kernel.archive)
        if denial:
            break
    assert denial
    state = inspector._state(pair.source.claim, pair.target.claim, denial)

    def replay(p=pair, s=state):
        return formal.v2_formal_target_exclusion(p, s, denial.receipt_id, proof, v2_kernel, "manifest")

    receipt = replay()
    assert receipt and receipt.verified and receipt.neg_rechecked
    assert receipt.dependencies == ((denial.receipt_id, state.evidence[0].version),
                                    *((f"claim:{c.claim_id}", c.claim_version) for c in state.claims))
    assert replay(s=replace(state, revoked=(denial.receipt_id,))) is None
    for end in ("source", "target"):
        demand = getattr(pair, end)
        altered = replace(demand, origin=replace(demand.origin, bundle_id="different"))
        assert replay(replace(pair, **{end: altered})) is None


@pytest.mark.parametrize(("module", "term"), [
    ("Batteries.Data.AssocList.Lemmas", "List.length (List.replaceF Option.some [x])"),
    ("Batteries.Recycling.RBTree.Lemmas",
     "List.length [RBTree.RBNode.Path.fill' (.node .black .nil x .nil, .root)]"),
])
def test_v2_sibling_import_demand_and_paired_exclusion(tmp_path, v2_kernel, module, term):
    # Compile only the proper sources and two synthetic declarations. Neither
    # the inspector nor either endpoint needs a solution module here.
    imports = formal.V2_PROPER_IMPORTS[module]
    assert len(imports) == 2
    recipe = formal._v2_prepare_family(v2_kernel._release, tmp_path, imports)
    build, marker, _ = recipe.partition("exec lean ")
    assert marker
    decls = (tmp_path / "Header.lean").read_text() + f"""
theorem sideBound (x : Nat) (h : x ≤ {term}) : x ≤ {term} := h
theorem sideExact (x : Nat) (h : x = {term}) : x = {term} := h
"""
    goals = _inspect_synthetic_declarations(
        decls, module=module, build=build, mounts=("--ro-bind", str(tmp_path), "/src"))
    inventory = tuple(d for t in goals.values() for d in _formal_demands(t, v2_kernel)
                      if d.trace.rule == "DROP_HYP")
    assert len(inventory) == 2 and all(d.trace.proper_imports == imports for d in inventory)
    pair, = formal.plan_v2_formal_pairs(inventory, v2_kernel)
    mapping = pair.mapping
    assert pair.rule == "EQ_TO_LE" and mapping.imports == imports
    assert formal.v2_verify_batteries_map(mapping, v2_kernel.archive)
    assert not formal.v2_verify_batteries_map(replace(mapping, imports=imports[:1]), v2_kernel.archive)
    proof = "fun h => (by decide : ¬ (5 ≤ 1)) (h 5)"
    context = formal.formal_context(pair, "manifest")
    denial = formal.v2_batteries_source_refutation(imports, mapping.source, proof, context, v2_kernel.archive)
    assert denial and denial.verified
    state = inspector._state(mapping.source, mapping.target, denial)
    receipt = formal.v2_batteries_target_exclusion(
        mapping, state, denial.receipt_id, proof, v2_kernel.archive)
    assert receipt and receipt.verified and receipt.entailment_checked and receipt.neg_rechecked
    assert formal.v2_batteries_target_exclusion(
        mapping, replace(state, revoked=(denial.receipt_id,)), denial.receipt_id, proof, v2_kernel.archive) is None
    _check_cached_endpoint_versions(state, lambda s, eid: formal.v2_formal_target_exclusion(
        pair, s, eid, proof, v2_kernel, "manifest"))
    assert formal.certify_instantiated_nonreversibility(pair, v2_kernel).verified


@pytest.fixture(scope="module")
def v2_transition_asts(v2_kernel):
    return _inspect_synthetic_declarations("""
theorem predGuard (x : Nat) (h : x ≠ 0) : Nat.pred x < x := Nat.pred_lt h
theorem notEqGuard (x : Nat) (h : ¬ (x = 0)) : Nat.pred x < x := Nat.pred_lt h
theorem symmGuard (x : Nat) (h : 0 ≠ x) : Nat.pred x < x := Nat.pred_lt (Ne.symm h)
theorem positiveGuard (x : Nat) (h : 0 < x) : Nat.pred x < x := Nat.pred_lt (Nat.ne_of_gt h)
theorem tailGuard {α : Type} (x : List α) (h : x ≠ []) : x.tail.length < x.length := by
  cases x <;> first | exact (h rfl).elim | exact Nat.lt_succ_self _
theorem orderGuard (x y : Nat) (h : x < y) : x ≤ y := Nat.le_of_lt h
theorem weakGuard (x y : Nat) (h : x ≤ y) : x < Nat.succ y := Nat.lt_succ_of_le h
theorem literalFin (x : Fin 3) (h : x.val ≠ 0) : Nat.pred x.val < x.val := Nat.pred_lt h
theorem badIdx (x : Fin (@Min.min Nat (@minOfLe Nat ⟨Nat.le⟩ Nat.decLe) 3 4))
    (h : x.val ≠ 0) : Nat.pred x.val < x.val := Nat.pred_lt h
theorem oppositeIdx (x : Fin (@Min.min Nat (@minOfLe Nat (LE.opposite instLENat)
    (@Std.OppositeOrderInstances.instDecidableLEOpposite Nat instLENat Nat.decLe)) 3 2))
    (h : x.val ≠ 0) : Nat.pred x.val < x.val := Nat.pred_lt h
theorem wrappedIdx (x : Fin (id 3)) (h : x.val ≠ 0) : Nat.pred x.val < x.val := Nat.pred_lt h
theorem vectorIdx (x : List (Vector Nat (id 2))) (h : x ≠ []) : x.tail.length < x.length := by
  cases x <;> first | exact (h rfl).elim | exact Nat.lt_succ_self _
theorem directStrictGuard (x y : Nat) (h : Nat.lt x y) : x ≤ y := Nat.le_of_lt h
theorem directWeakGuard (x y : Nat) (h : Nat.le x y) : x < Nat.succ y := Nat.lt_succ_of_le h
theorem directStrict (x y : Nat) (h : Nat.lt x y) : Nat.le x y := Nat.le_of_lt h
theorem directWeak (x y : Nat) (h : Nat.le x y) : Nat.lt x (Nat.succ y) := Nat.lt_succ_of_le h
theorem directOne (x : Nat) (h : Nat.le 1 x) : Nat.lt (Nat.pred x) x := Nat.pred_lt (Nat.ne_of_gt h)
theorem directStrictOne (x : Nat) (h : Nat.lt 0 x) : Nat.pred x < x := Nat.pred_lt (Nat.ne_of_gt h)
theorem directWeakOne (x : Nat) (h : Nat.le 1 x) : Nat.pred x < x := Nat.pred_lt (Nat.ne_of_gt h)
theorem lengthsGuard (x y : List Nat) (h : x.length < y.length) : x.length ≤ y.length := Nat.le_of_lt h
theorem permGuard (x y : List Nat) (h : x.Perm y) : x.length = y.length := h.length_eq
theorem finGuard {n : Nat} (x : Fin n) (h : x.val ≠ 0) : Nat.pred x.val < x.val := Nat.pred_lt h
theorem listGuard (x : Nat) (h : [1,2].contains x ≠ false) : Nat.pred x < x := by
  cases x <;> first | exact (h rfl).elim | exact Nat.lt_succ_self _
theorem demGuard (x : Nat) (h : decide (x ≠ 1 ∧ x ≠ 2) ≠ true) : Nat.pred x < x := by
  cases x <;> first | exact (h rfl).elim | exact Nat.lt_succ_self _
theorem notAndGuard (x : Nat) (h : ¬ (x ≠ 1 ∧ x ≠ 2)) : Nat.pred x < x := by
  cases x <;> first | exact (h (by decide)).elim | exact Nat.lt_succ_self _
theorem equalityGuard (x : Nat) (h : x = 1) : Nat.pred x < x := by rw [h]; decide
theorem orGuard (x : Nat) (h : x = 1 ∨ x = 2) : Nat.pred x < x := by
  rcases h with h | h <;> rw [h] <;> decide
theorem compositeGuard (x : Nat) (h : Nat.pred x ≠ 0) : Nat.pred x < x := by
  cases x <;> first | exact (h rfl).elim | exact Nat.lt_succ_self _
theorem nonzeroConstantGuard (x : Nat) (h : x ≠ 1) : 1 ≠ x := Ne.symm h
theorem conditionalGuard (x : Nat) (h : x > (if True then 0 else 1)) : Nat.pred x < x :=
  Nat.pred_lt (Nat.ne_of_gt h)
theorem hiddenBool (x : List ((fun (_ : Type) => Bool) Nat)) (h : x ≠ []) : x.tail.length < x.length := by
  cases x <;> first | exact (h rfl).elim | exact Nat.lt_succ_self _
theorem hiddenConditional (x : List ((fun (_ : Type) => if True then Nat else Bool) Nat))
    (h : x ≠ []) : x.tail.length < x.length := by
  cases x <;> first | exact (h rfl).elim | exact Nat.lt_succ_self _
theorem hiddenMem (x : Fin 3)
    (h : @Fin.val (Function.const Prop 3 (List.Mem x.val [1,2])) x ≠ 0) :
    Nat.pred x.val < x.val := Nat.pred_lt h
theorem hiddenIndex (x : Fin 3) (h : @Fin.val (id 3) x ≠ 0) :
    Nat.pred x.val < x.val := Nat.pred_lt h
theorem hiddenLength (x : List Nat) (h : @List.length (id Nat) x ≠ 0) :
    Nat.pred x.length < x.length := Nat.pred_lt h
theorem hiddenPerm (x y : List Nat) (h : @List.Perm (id Nat) x y) :
    x.length = y.length := h.length_eq
theorem hiddenNe (x : List Nat) (h : @Ne (List (id Nat)) x []) : x.tail.length < x.length := by
  cases x <;> first | exact (h rfl).elim | exact Nat.lt_succ_self _
-- Here the projection index and binder agree. Inspect the entire index.
theorem indexMem (x : Fin (Prod.fst (3, List.Mem 1 [1,2]))) (h : x.val ≠ 0) :
    Nat.pred x.val < x.val := Nat.pred_lt h
theorem indexOfNat (x : Fin (@OfNat.ofNat Nat (nat_lit 4) ⟨3⟩)) (h : x.val ≠ 0) :
    Nat.pred x.val < x.val := Nat.pred_lt h
theorem indexLT (x : Fin (Prod.fst (3, @LT.lt Nat ⟨Nat.lt⟩ 1 2))) (h : x.val ≠ 0) :
    Nat.pred x.val < x.val := Nat.pred_lt h
theorem indexLE (x : Fin (Prod.fst (3, @LE.le Nat ⟨Nat.le⟩ 1 2))) (h : x.val ≠ 0) :
    Nat.pred x.val < x.val := Nat.pred_lt h
theorem indexGT (x : Fin (Prod.fst (3, @GT.gt Nat ⟨Nat.lt⟩ 1 2))) (h : x.val ≠ 0) :
    Nat.pred x.val < x.val := Nat.pred_lt h
theorem indexGE (x : Fin (Prod.fst (3, @GE.ge Nat ⟨Nat.le⟩ 1 2))) (h : x.val ≠ 0) :
    Nat.pred x.val < x.val := Nat.pred_lt h
theorem enumerated (x : Vector Nat 2) (h : x.toList = [0,1] ∨ x.toList = [1,0]) : x.toList ≠ [] := by
  rcases h with h | h <;> rw [h] <;> decide
theorem unrelated (x : Nat) : x + 0 = x := rfl
theorem unrelatedList (x : List Nat) : x.length = x.length := rfl
""")


@pytest.mark.parametrize(("source", "target", "limit", "assembly"), [
    ("∀ (a b c d : Bool), a = b ∧ c = d", "∀ (a b c d : Bool), (a = b ∧ c = d) ∧ d = a",
     256, "And.intro"),
    ("∀ x : Bool, x = true → x = true", "∀ x : Bool, False → x = true → x = true",
     2, "fun _ =>"),
])
def test_reverse_explicit_assembly_spends_the_same_goal_budget(
        monkeypatch, v2_kernel, v2_planned_pairs, source, target, limit, assembly):
    pair = next(p for p in v2_planned_pairs if p.rule == "CONJ_PROJ_LEFT")
    pair = replace(pair, mapping=replace(pair.mapping, source=source, target=target))
    assert len(formal._reverse_instances(pair.mapping, v2_kernel)[-1]) == limit
    root = v2_kernel.canonical(_B_IMPORTS, f"({source}) → ({target})")
    assert root
    submitted = set()
    check = v2_kernel.check

    def observe(imports, statement, proof, **kwargs):
        if proof.startswith("fun h ") and v2_kernel.canonical(imports, statement) == root:
            submitted.add(proof)
        return check(imports, statement, proof, **kwargs)

    monkeypatch.setattr(v2_kernel, "check", observe)
    monkeypatch.setattr(formal, "_REVERSE_CANDIDATE_LIMIT", limit)
    with pytest.raises(formal._ReverseBudgetExhausted):
        formal.find_constructive_reverse_alias(pair.mapping, v2_kernel)
    result = formal.certify_instantiated_nonreversibility(pair, v2_kernel)
    assert not result.verified and not result.sep_prop and result.reverse_proof is None
    assert len(submitted) == limit and all(assembly not in p for p in submitted)


@pytest.mark.parametrize("name", ["badIdx", "oppositeIdx"])
def test_transition_rechecks_dictionaries_even_if_index_filter_is_bypassed(
        monkeypatch, v2_transition_asts, v2_kernel, name):
    theorem = v2_transition_asts[name]
    monkeypatch.setattr(formal, "_admissible_transition_guard", lambda *_: True)
    candidate = formal._reserved_candidate(theorem)
    assert candidate is not None
    result = formal.verify_v2_formal_transition(candidate, _B_IMPORTS, v2_kernel, theorem)
    assert not result["verified"] and result["obligations"] == {}


@pytest.mark.parametrize(("name", "substs", "swap"), [
    ("predGuard", (), "unrelated"), ("tailGuard", (("v0", "Nat"),), "unrelatedList"),
    ("notEqGuard", (), "unrelated"), ("symmGuard", (), "unrelated"),
    ("positiveGuard", (), "unrelated"), ("weakGuard", (), "unrelated"),
    ("literalFin", (), "finGoal"),
    ("directStrictGuard", (), "unrelated"), ("directWeakGuard", (), "unrelated"),
    ("directStrict", (), "unrelated"), ("directWeak", (), "unrelated"), ("directOne", (), "unrelated"),
    ("directStrictOne", (), "unrelated"), ("directWeakOne", (), "unrelated"),
    ("lengthsGuard", (), "unrelatedList"),
    ("orderGuard", (), "unrelated"), ("permGuard", (), "unrelatedList"),
    ("finGuard", (("v0", "3"),), "finGoal"),
])
def test_v2_client_bound_transition_proves_five_obligations(
        v2_transition_asts, v2_synthetic_asts, v2_kernel, name, substs, swap):
    theorem = v2_transition_asts[name]
    item = dict(group=theorem.module, client=name, id=name, split="Eval", stream_kind="reserved",
                challenge_receipt=theorem.receipt)
    (_, imports, candidate), = formal.formal_transitions(
        {"transition_clients": [item]}, {(theorem.module, name): theorem}, v2_kernel)
    assert candidate.source_decl == name and candidate.source_ast_digest == theorem.ast_digest
    assert candidate.binder_substitutions == substs
    assert candidate.dropped_hyp_path == (3,) * (len(inspector._telescope(theorem.expr)[0]) - 1) + (2,)
    result = formal.verify_v2_formal_transition(candidate, imports, v2_kernel, source_theorem=theorem)
    assert result["obligations"] == dict.fromkeys(("O1", "O2", "O3", "O4", "O5"), True), result
    assert result["verified"] and result["allowed_axioms"] == [] and result["ast_replayed"]
    invariant = result["old_guard_invariant"]
    if name.startswith("direct"):
        predicate = "Nat.lt" if "Strict" in name else "Nat.le"
        assert all(predicate in prop for prop in (
            candidate.new_prop, candidate.guard_witness_prop, invariant["statement"]))
    if name in {"directStrict", "directWeak", "directOne"}:
        assert ("Nat.le" if name == "directStrict" else "Nat.lt") in candidate.old_prop
        assert v2_kernel.check(imports, f"¬ ({candidate.old_prop})", candidate.old_refutation_proof)
    assert invariant["grammar"] == ("InOldGuard2" if candidate.is_binary_guard else "InOldGuard1")
    assert invariant["good"] != invariant["bad"]
    assert v2_kernel.check(imports, invariant["statement"], invariant["proof"])
    assert not v2_kernel.check(imports, invariant["statement"].replace("¬ InOld", "InOld"),
                               invariant["proof"])
    for source in (None, (v2_transition_asts | v2_synthetic_asts)[swap]):
        assert not formal.verify_v2_formal_transition(
            candidate, imports, v2_kernel, source_theorem=source)["verified"]
    for edit in (dict(guard_witness_prop="True", guard_witness_proof="True.intro"),
                 dict(new_prop="True"), dict(old_prop="False"), dict(source_ast_digest="wrong"),
                 dict(dropped_hyp_path=(99,)), dict(binder_substitutions=(("v0", "1"),))):
        assert not formal.verify_v2_formal_transition(
            replace(candidate, **edit), imports, v2_kernel, source_theorem=theorem)["verified"]


@pytest.mark.parametrize("module", ["Batteries.Data.AssocList.Lemmas", "Batteries.Recycling.RBTree.Lemmas"])
def test_v2_transition_requires_both_proper_imports(v2_kernel, v2_transition_asts, module):
    original = v2_transition_asts["predGuard"]
    theorem = formal._inspected_theorem(inspector._Theorem(
        original.name, module, "test", sha256(original.type_text.encode()).hexdigest(), original.expr),
        original.type_text)
    item = dict(group=module, client=theorem.name, id=theorem.name, split="Eval",
                stream_kind="reserved", challenge_receipt=theorem.receipt)
    (_, imports, candidate), = formal.formal_transitions(
        {"transition_clients": [item]}, {(module, theorem.name): theorem}, v2_kernel)
    assert imports == formal.V2_PROPER_IMPORTS[module] and len(imports) == 2
    result = formal.verify_v2_formal_transition(candidate, imports, v2_kernel, theorem)
    assert result["verified"] and result["obligations"] == dict.fromkeys(("O1", "O2", "O3", "O4", "O5"), True)
    assert not formal.verify_v2_formal_transition(candidate, imports[:1], v2_kernel, theorem)["verified"]


@pytest.mark.parametrize("name", ["hiddenBool", "hiddenConditional"])
def test_v2_guard_scans_lambda_heads_in_implicit_type_arguments(name, v2_transition_asts):
    theorem = v2_transition_asts[name]
    assert formal._authenticated(theorem)
    binders, _ = inspector._telescope(theorem.expr)
    domains = {v: d for v, d, prop in binders[:-1] if not prop}
    assert not formal._admissible_transition_guard(binders[-1][1], set(domains), domains)
    assert formal._reserved_candidate(theorem) is None


@pytest.mark.parametrize("name", [
    "listGuard", "demGuard", "notAndGuard", "equalityGuard", "orGuard",
    "compositeGuard", "nonzeroConstantGuard", "conditionalGuard",
    "hiddenMem", "hiddenIndex", "hiddenLength", "hiddenPerm", "hiddenNe",
    "badIdx", "oppositeIdx", "wrappedIdx", "vectorIdx",
    "indexMem", "indexOfNat", "indexLT", "indexLE", "indexGT", "indexGE",
])
def test_v2_transition_guard_grammar_rejects_encoded_or_indirect_predicates(
        name, v2_transition_asts, v2_kernel, monkeypatch):
    theorem = v2_transition_asts[name]
    assert formal._authenticated(theorem, v2_kernel)
    binders, _ = inspector._telescope(theorem.expr)
    domains = {v: d for v, d, prop in binders[:-1] if not prop}
    assert not formal._admissible_transition_guard(binders[-1][1], set(domains), domains)
    assert formal._reserved_candidate(theorem) is None
    # Replay a candidate carrying the exact offending guard, even if a planner
    # were to supply it after skipping its own grammar check.
    with monkeypatch.context() as patch:
        patch.setattr(formal, "_admissible_transition_guard", lambda *_: True)
        candidate = formal._reserved_candidate(theorem)
    assert candidate is not None
    for bypass_planner in (False, True):
        if bypass_planner:
            monkeypatch.setattr(formal, "_reserved_candidate", lambda _: candidate)
        result = formal.verify_v2_formal_transition(candidate, _B_IMPORTS, v2_kernel, theorem)
        assert not result["verified"] and result["obligations"] == {}


@pytest.mark.parametrize(("carrier", "arity"), [("Batteries.AssocList", 2), ("RBTree.RBNode", 1)])
def test_v2_transition_guard_binds_each_implicit_carrier_argument(carrier, arity):
    def app(name, *args):
        return ["app", ["const", name], list(args)]

    nat, x = ["const", "Nat"], ["var", "x"]
    params = [nat] * arity
    domains = {"x": app(carrier, *params)}

    def guards(types):
        typ, nil = app(carrier, *types), app(carrier + ".nil", *types)
        yield app("Ne", typ, x, nil)
        yield app("Not", app("Eq", typ, nil, x))
        if carrier == "Batteries.AssocList":
            yield app("Ne", nat, app(carrier + ".length", *types, x), ["nat", "0"])

    for guard in guards(params):
        assert formal._admissible_transition_guard(guard, {"x"}, domains)
    for index in range(arity):
        altered = params.copy()
        altered[index] = app("id", ["sort", "1"], nat)
        for guard in guards(altered):
            assert not formal._admissible_transition_guard(guard, {"x"}, domains)


@pytest.mark.parametrize("name", ["wrapped", "finGoal", "permGoal", "equal", "asList", "enumerated",
                                  "unrelated", "unrelatedList", "trivialIdentity"])
def test_v2_unrelated_or_manufactured_transition_rejected(
        name, v2_transition_asts, v2_synthetic_asts, v2_kernel):
    t = (v2_transition_asts | v2_synthetic_asts)[name]
    assert formal._authenticated(t, v2_kernel)
    assert formal._reserved_candidate(t) is None
    item = dict(group=t.module, client=name, id=name, split="Eval", stream_kind="reserved",
                challenge_receipt=t.receipt)
    assert not formal.formal_transitions({"transition_clients": [item]}, {(t.module, name): t}, v2_kernel)
    c = formal._reserved_candidate(v2_transition_asts["predGuard"])
    assert not formal.verify_v2_formal_transition(c, _B_IMPORTS, v2_kernel, source_theorem=t)["verified"]


@pytest.mark.parametrize("name", ["equal", "boolGoal", "permGoal", "atIndex", "finGoal"])
def test_v2_constructor_specialization_preserves_dependencies(v2_kernel, v2_synthetic_asts, name):
    goal = v2_synthetic_asts[name]
    instances = [d for d in _formal_demands(goal, v2_kernel) if d.trace.rule == "SPECIALIZE_GOAL"]
    assert instances and all(d.trace.binder_substitutions for d in instances)
    if name == "atIndex":
        assert all("Vector.get" in d.claim and "headD" not in d.claim for d in instances)


def test_v2_planner_rejects_forged_or_cross_partition_demands(v2_planned_pairs, v2_kernel):
    a, b = v2_planned_pairs[0].source, v2_planned_pairs[0].target
    with pytest.raises(ValueError, match="unreplayable"):
        formal.plan_v2_formal_pairs((replace(a, claim="True"), b), v2_kernel)
    for change in (dict(split="D2"), dict(stream_kind="intervened")):
        altered = replace(a, origin=replace(a.origin, **change))
        assert not formal.plan_v2_formal_pairs((altered, b), v2_kernel)
    assert not formal.plan_v2_formal_pairs((a, a), v2_kernel)


def test_v2_binary_transition_guard_witness_is_bound(v2_kernel, v2_transition_asts):
    t = v2_transition_asts["orderGuard"]
    candidate = formal._reserved_candidate(t)
    swapped = replace(candidate, guard_witness_prop="∃ (x y : Nat), y < x ∧ x ≠ y",
                      guard_witness_proof="⟨1, 0, by decide, by decide⟩")
    assert not formal._guard_obligation(swapped, _B_IMPORTS, v2_kernel)
    assert not formal.verify_v2_formal_transition(swapped, _B_IMPORTS, v2_kernel, t)["verified"]


@pytest.mark.parametrize("corrupt_receipt", [False, True])
def test_v2_transition_requires_two_authenticated_reserved_families(
        tmp_path, monkeypatch, v2_transition_asts, v2_kernel, corrupt_receipt):
    manifest, kwargs = _release(tmp_path, monkeypatch)
    manifest["arena_a"] = dict(selected=[])
    perm = v2_transition_asts["permGuard"]
    fin = v2_transition_asts["finGuard"]
    fin = formal._inspected_theorem(inspector._Theorem(
        fin.name, "Batteries.Data.Fin.Lemmas", "fin-receipt",
        sha256(fin.type_text.encode()).hexdigest(), fin.expr), fin.type_text)
    goals = {(t.module, t.name): t for t in (perm, fin)}
    clients = [dict(group=t.module, client=t.name, id=t.name, split="Eval", stream_kind="reserved",
                    challenge_receipt=t.receipt) for t in goals.values()]
    transitions = formal.formal_transitions({"transition_clients": clients}, goals, v2_kernel)
    first, (origin, imports, candidate) = transitions
    if corrupt_receipt:
        transitions = first, (replace(origin, challenge_receipt="wrong"), imports, candidate)
    monkeypatch.setattr(census, "_prepare_plans", lambda _: nullcontext((
        census._Plan((), (), ()), census._Plan((), (), transitions), v2_kernel)))
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["arena_b"]["transition_candidates"] == int(not corrupt_receipt)
    checks = [e["check"] for e in _events(kwargs) if e["record_type"] == "transition"]
    assert [c["verified"] for c in checks] == [True, not corrupt_receipt]
    if corrupt_receipt:
        assert checks[1]["rejection_reason"] == "UNAUTHORIZED_TRANSITION"


def test_v2_order_conversion_rejects_definitionally_equal_nat_terms(v2_kernel):
    mapping = formal_maps.BatteriesPositiveMap(
        _B_IMPORTS, "∀ (x : Nat), x + 0 ≤ x", "∀ (x : Nat), x + 0 = x",
        "fun hB x => Nat.le_of_eq (hB x)", "EQ_TO_LE")
    assert not formal.verify_structural_properness(mapping, v2_kernel)[0]


def test_v2_formal_ladder_collapses_direct_cuts_and_preserves_vector_size(v2_planned_pairs):
    pair = next(p for p in v2_planned_pairs if p.rule == "EQ_TO_LE")

    def variant(size, threshold):
        def endpoint(d, op):
            statement = f"∀ (x : Vector Nat {size}), x.toList.length {op} {threshold}"
            return replace(d, claim=statement, key=formal_maps.claim_id(statement))
        return replace(pair, source=endpoint(pair.source, "≤"), target=endpoint(pair.target, "="))

    assert formal.formal_ladder_key(variant(2, 0)) == formal.formal_ladder_key(variant(2, 1))
    assert formal.formal_ladder_key(variant(2, 0)) != formal.formal_ladder_key(variant(3, 0))
    edited = replace(pair, **{
        side: replace(d, claim=d.claim.replace("nat_lit 3", "nat_lit 4"), key=f"changed-{side}")
        for side, d in (("source", pair.source), ("target", pair.target))})
    assert formal.formal_ladder_key(pair) == formal.formal_ladder_key(edited)


def _set_test_mask(source, mask):
    source.update(eligible_dates=mask, eligible_dates_sha256=v2_manifest._digest(mask))


def _synthetic_measurements(ranks):
    arena = dict(selected=list(ranks), sources={}, unmodified=[], base_bundles=[], transition_clients=[])
    measurements = {}
    for rank in ranks:
        spec = models.ARENA_A_V2_SPECS[rank]
        conditions = dict.fromkeys(spec.condition_fields, "controlled")
        rows = []
        for client in ("c1", "c2"):
            arena["unmodified"].append(dict(client=client, group=rank, split="D1",
                                              stream_kind="unmodified", id=rank + client))
            for i in range(32):
                fields = {**conditions, spec.covariate: "1", spec.response: str((i % 2)*2000000)}
                rows.append(ParsedRow(fields, client, str(i), False))
        transition = census._EXOGENOUS_TRANSITION_SPECS[rank]
        for x in (0, spec.transition_knot, 2*spec.transition_knot):
            fields = {**conditions, spec.response: "secret Eval"}
            if transition:
                fields[transition[0]] = str(x)
            rows.append(ParsedRow(fields, "reserved", "design", False))
        arena["transition_clients"].append(dict(client="reserved", group=rank, split="Eval",
                                                 stream_kind="reserved", id=rank + "-reserved"))
        arena["sources"][rank] = dict(
            bundles={"c1": "D1", "c2": "D1", "reserved": "Eval"}, assets=[],
            splits={"D1": {"rows": 64}, "Eval": {"rows": 3}}, rows=len(rows),
            table_sha256="f"*64, raw_set_sha256=sha256(rank.encode()).hexdigest())
        if rank == "8":
            from datetime import date, timedelta
            mask = {}
            for i, row in enumerate(rows):
                day = (date(2001, 1, 1) + timedelta(days=i)).isoformat()
                row.fields["Date"] = day
                mask.setdefault(row.unit_id, []).append(day)
            _set_test_mask(arena["sources"][rank], mask)
        measurements[rank] = rows
    return arena, measurements


def _three_point_measurements(ranks):
    arena, data = _synthetic_measurements(ranks)
    for rank, rows in data.items():
        spec = models.ARENA_A_V2_SPECS[rank]
        for i, row in enumerate(rows):
            if row.group_id == "reserved":
                continue
            position = i % 3
            row.fields[spec.covariate] = str(position * spec.transition_knot)
            peak = (position == 1) == (row.group_id == "c1")
            row.fields[spec.response] = "2000000" if peak else "0"
    return arena, data


def _install_synthetic_measurements(monkeypatch, measurements):
    monkeypatch.setattr(census, "_assets", lambda *_: {})
    monkeypatch.setattr(census, "_archive_rows", lambda rank, *_: measurements[rank])


@pytest.mark.parametrize("rank", tuple(models.ARENA_A_V2_SPECS))
def test_design_reads_only_authorized_covariates_or_exact_history(tmp_path, monkeypatch, rank):
    from datetime import date, timedelta

    spec = models.ARENA_A_V2_SPECS[rank]
    owners = {"c1": "D1", "c2": "D2", "cal": "Cal", "reserved": "Eval"}
    arena = _archive_fixture(rank, (), owners, {split: 32 for split in owners.values()})
    reads, expected, rows, calendar = [], [], [], {}
    for client, split in owners.items():
        unit = f"unit-{client}"
        calendar[unit] = []
        previous = None
        for j in range(32):
            i = len(rows)
            day = date(2013, 2, 1) + timedelta(days=j)
            calendar[unit].append(day.isoformat())
            fields = dict.fromkeys(spec.condition_fields, "fixed")
            fields.update(Year=day.year, Month=day.month, Day=day.day,
                          Timestamp=day.isoformat(), Date=day.isoformat())
            fields[spec.response] = lambda i=i: reads.append(i) or i
            fields[spec.covariate] = str(i)
            rows.append(ParsedRow(fields, client, unit, False))
            identity = rank, split, client, unit, i
            active = v2_manifest.row_view(identity) == models.K0_C0_WITNESS_VIEW
            if active and (rank not in {"6", "7", "R1"} or previous):
                expected.append((client, i - int(rank in {"6", "7", "R1"})))
            previous = active
    if rank in v2_manifest._CALENDAR_RANKS:
        _set_test_mask(arena["sources"][rank], calendar)
    _install_synthetic_measurements(monkeypatch, {rank: rows})
    design = census._screened(tmp_path, arena, rank, "design")
    assert expected and [(client, x) for (_, client, _), x in design] == expected
    assert reads == ([x for _, x in expected] if rank in {"6", "7", "R1"} else [])


def test_neutral_intervened_origins_never_read_statistical_or_reserved_targets(tmp_path, monkeypatch):
    arena, data = _synthetic_measurements(("3",))
    for i, origin in enumerate(arena.pop("unmodified")):
        arena["base_bundles"].append(dict(origin, stream_kind="intervened", stratum=("S-", "C0")[i]))
    arena["unmodified"] = []
    rows = data["3"]
    rows.append(ParsedRow({"Compressive_Strength": "secret Cal"}, "cal", "control", False))
    source = arena["sources"]["3"]
    source["bundles"]["cal"] = "Cal"
    source["splits"]["Cal"] = {"rows": 1}
    source["rows"] += 1
    reads = []

    class Instrumented(dict):
        def __getitem__(self, key):
            if key == "Compressive_Strength":
                reads.append(self.index)
            return super().__getitem__(key)

        def items(self):
            raise AssertionError("full-table replay would disclose the response")

    for index, row in enumerate(rows):
        fields = Instrumented(row.fields)
        fields.index = index
        rows[index] = replace(row, fields=fields)
    _install_synthetic_measurements(monkeypatch, data)
    identities = list(census._row_identities(tmp_path, arena))
    assert len(identities) == len(rows)
    views = v2_manifest.partition_evidence_views(identities)
    for identity in views[v2_manifest.CONFIRMATION_STAT_VIEW]:
        if identity[1] == "D1":
            rows[identity[-1]].fields["Compressive_Strength"] = "secret confirmation"
    assert census._screened(tmp_path, arena, "3", "strata")
    reserved = census._screened(tmp_path, arena, "3", "reserved")
    assert [v for (rank, client, conditions), v in reserved if client == "reserved"] == [0, 28, 56]
    assert reads == []
    source["rows"] += 1
    with pytest.raises(ValueError, match="identity mismatch"):
        census._screened(tmp_path, arena, "3", "evidence")
    assert reads == []
    source["rows"] -= 1
    source["table_sha256"] = "0"*64
    results = census._screened(tmp_path, arena, "3", "evidence")
    assert {r.client_id for _, r in results} == {"c1", "c2"}
    assert reads == sorted(r[-1] for r in views[v2_manifest.K0_C0_WITNESS_VIEW])


def _archive_fixture(rank, paths, bundles, counts):
    assets = []
    for path in paths:
        receipt = dict(url=path.name, sha256=sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
        assets.append(dict(path="workflow/stage0_k0/" + path.name, receipt=receipt))
    source = dict(bundles=bundles, splits={k: {"rows": v} for k, v in counts.items()},
                  rows=sum(counts.values()), assets=assets, raw_set_sha256="a"*64)
    arena = dict(selected=[rank], sources={rank: source}, unmodified=[], base_bundles=[], transition_clients=[])
    for client, split in bundles.items():
        if split != "Cal":
            reserved = split == "Eval"
            arena["transition_clients" if reserved else "unmodified"].append(
                dict(client=client, group=rank, split=split, id=rank + client,
                     stream_kind="reserved" if reserved else "unmodified"))
    return arena


def test_fan_lag_uses_only_same_configuration_prior_window_and_same_view(tmp_path, monkeypatch):
    path = tmp_path / "accelerometer.zip"
    data = ["wconfid,pctid,x,y,z"]
    for config, speed, windows in [(1, 20, 24), (2, 10, 5)]:
        for i in range(windows):
            data.extend([f"{config},{speed},{i+1},0,0"] * 100)
    with ZipFile(path, "w") as archive:
        archive.writestr("accelerometer (1).csv", "\n".join(data))
    a, b = "[1, 20]", "[2, 10]"
    arena = _archive_fixture("6", [path], {a: "D2", b: "Eval"}, {"D2": 24, "Eval": 5})
    original, reads = census._window_rms, []

    def observe(window, axes):
        reads.append(window[0][:4])
        return original(window, axes)

    monkeypatch.setattr(census, "_window_rms", observe)
    ids = list(census._row_identities(tmp_path, arena))
    assert census._screened(tmp_path, arena, "6", "strata")
    assert census._screened(tmp_path, arena, "6", "reserved") == []
    assert not reads
    results = census._screened(tmp_path, arena, "6", "evidence")
    expected = {i for i in range(1, 24) if all(
        v2_manifest.row_view(ids[j]) == v2_manifest.K0_C0_WITNESS_VIEW for j in (i-1, i))}
    assert expected and {link[3][-1] for link, _ in results} == expected
    assert all((r.x, r.y) == (link[3][-1], link[3][-1]+1) for link, r in results)
    assert set(reads) == {b"1,20"}


def test_view_linking_respects_missing_days_and_does_not_cross_into_confirmation(tmp_path, monkeypatch):
    arena, measurements = _synthetic_measurements(("R1",))
    rows = measurements["R1"][:24]
    for i, row in enumerate(rows):
        row.fields["Timestamp"] = f"2013-01-{i+1+(i >= 13):02} 00:00:00"
        row.fields["Load_kW_lag_1d"] = "unauthorized lag"
        row.fields["Load_kW"] = str(i)
        rows[i] = replace(row, unit_id="u")
    source = arena["sources"]["R1"]
    source.update(bundles={"c1": "D1"}, splits={"D1": {"rows": len(rows)}}, rows=len(rows))
    _set_test_mask(source, {"u": [r.fields["Timestamp"][:10] for r in rows]})
    _install_synthetic_measurements(monkeypatch, {"R1": rows})
    links = {}
    identities = list(census._row_identities(tmp_path, arena, lag_predecessors=links))
    assert identities[13] not in links and links[identities[14]] == identities[13]
    records = census._screened(tmp_path, arena, "R1", "evidence")
    expected = {current: prev for current, prev in links.items()
                if all(v2_manifest.row_view(r) == v2_manifest.K0_C0_WITNESS_VIEW for r in (prev, current))}
    assert expected and {link[3]: link[4] for link, _ in records} == expected
    assert all(r.x + 1 == r.y for _, r in records)


def test_reserved_gas_species_cannot_be_pooled_for_determinant(tmp_path, monkeypatch):
    from types import SimpleNamespace

    path = tmp_path / "gas_drift.zip"
    with ZipFile(path, "w") as archive:
        for batch in range(1, 11):
            body = "1;1 1:secret\n2;100 1:secret\n3;200 1:secret\n" if batch == 10 else "1;1 1:secret\n"
            archive.writestr(f"batch{batch}.dat", body)
    arena = _archive_fixture("5", [path], {str(i): "Cal" if i < 10 else "Eval" for i in range(1, 11)},
                             {"Cal": 9, "Eval": 3})
    monkeypatch.setattr(v2_manifest, "INPUT_ROOT", tmp_path)
    monkeypatch.setattr(census, "_gas_response", lambda *_: pytest.fail("protected gas target"))
    events = []
    run = SimpleNamespace(manifest={"arena_a": arena}, sync=lambda: None,
                          write=lambda name, **kw: events.append((name, kw)))
    totals, _ = census._evaluate_a(run, census._physical_plan(arena, {}))
    checks = [event["check"] for kind, event in events if kind == "transition"]
    assert totals["transition_candidates"] == 0 and len(checks) == 3
    assert {c["condition_filter"] for c in checks} == {(("gas_class", str(i)),) for i in (1, 2, 3)}
    assert not any(c["verified"] for c in checks)


@pytest.mark.parametrize(("ranks", "expected"), [(("5",), 0), (("5", "3"), 1)])
def test_arena_a_transition_requires_two_independent_reserved_projects(monkeypatch, ranks, expected):
    from types import SimpleNamespace

    arena, measurements = _synthetic_measurements(ranks)
    _install_synthetic_measurements(monkeypatch, measurements)
    plan = census._physical_plan(arena, {})
    # Repeating a verified use of one project cannot satisfy the second project requirement.
    plan = replace(plan, transitions=(*plan.transitions, plan.transitions[0]))
    events = []
    run = SimpleNamespace(manifest={"arena_a": arena}, sync=lambda: None,
                          write=lambda kind, **details: events.append((kind, details)))
    totals, _ = census._evaluate_a(run, plan)
    checks = [event["check"] for kind, event in events if kind == "transition"]
    assert len(checks) == len(ranks) + 1 and all(check["verified"] for check in checks)
    assert totals["transition_candidates"] == expected


def test_hydraulic_projection_authenticates_raw_receipts_without_late_tokens(tmp_path):
    path = tmp_path / "hydraulic.zip"
    raw = "0.100000000000000000000001"
    with ZipFile(path, "w") as archive:
        archive.writestr("profile.txt", "100 100 0 130 0\n")
        archive.writestr("TS1.txt", " ".join([raw]*20 + ["protected"]*40))
    arena = _archive_fixture("4", [path], {"[100, 100, 0, 130]": "Eval"}, {"Eval": 1})
    ((key, x),) = census._screened(tmp_path, arena, "4", "reserved")
    assert x == Fraction(raw) and len(key[-1]) == 4
    receipt = arena["sources"]["4"]["assets"][0]["receipt"]
    receipt["bytes"] += 1
    with pytest.raises(ValueError, match="raw archive"):
        census._screened(tmp_path, arena, "4", "identities")
    receipt["bytes"] -= 1
    receipt["sha256"] = "0"*64
    with pytest.raises(ValueError, match="raw archive"):
        census._screened(tmp_path, arena, "4", "identities")


def _calendar_archives(root):
    """Make the three K0-2 archives, including excluded targets, lags and activation days."""
    from datetime import date, datetime, timedelta
    from io import BytesIO

    from hegel_dual.stage0.arena_a_parsers import CAMELS_ATTRIBUTES, _quartiles

    splits = ("Cal", "D1", "D2", "Eval")
    beijing, nested = root / "beijing_aq.zip", BytesIO()
    with ZipFile(nested, "w") as archive:
        for i in range(12):
            lines = ["year,month,day,hour,PM2.5,TEMP,PRES,DEWP,RAIN,WSPM,station"]
            for year in range(2013, 2017):
                for h in range(48 * 24):
                    t = datetime(year, 2, 1) + timedelta(hours=h)
                    pm = "NA" if h == 48 else "42"
                    lines.append(f"{year},{t.month},{t.day},{t.hour},{pm},9,10,11,0,1,S{i:02}")
            archive.writestr(f"PRSA_Data_S{i:02}_years.csv", "\n".join(lines))
    with ZipFile(beijing, "w") as archive:
        archive.writestr("PRSA2017_Data_20130301-20170228.zip", nested.getvalue())
    yield "7", [beijing], {f"{i}:{2013+j}": s for i in range(3) for j, s in enumerate(splits)}

    blocks = _quartiles("8", map(str, range(1, 17)))
    paths = []
    for name, columns in CAMELS_ATTRIBUTES.items():
        path = root / f"camels_gb_v2_{name}_attributes.csv"
        lines = [",".join(("gauge_id", *columns))]
        lines.extend(f"{region}001" + ",1" * len(columns) for region in blocks)
        path.write_text("\n".join(lines))
        paths.append(path)
    for region, block in blocks.items():
        path = root / f"camels_gb_v2_hydromet_daily_timeseries_{region}001_dates.csv"
        lines = ["date,precipitation_cehgear,pet_chess,temperature_chess,discharge_spec"]
        for delta in range(238):
            day = date(1980 + block * 10, 10, 1) + timedelta(days=delta)
            discharge = "NA" if delta in (1, 7) else "14"
            lines.append(f"{day},10,11,12,{discharge}")
        path.write_text("\n".join(lines))
        paths.append(path)
    yield "8", paths, {k: splits[v] for k, v in blocks.items()}

    years = _quartiles("R1", range(16))
    electricity = root / "electricity.zip"
    lines = [";" + ";".join(f"M{i:02}" for i in range(32))]
    for year in range(2011, 2015):
        for quarter in range(84 * 96):
            stamp = datetime(year, 1, 1) + timedelta(minutes=(quarter + 1) * 15)
            loads = ["25" if quarter >= 2 * 96 and year == 2011 + years[i % 16] else "0"
                     for i in range(32)]
            lines.append(f'"{stamp}";' + ";".join(loads))
    with ZipFile(electricity, "w") as archive:
        archive.writestr("LD2011_2014.txt", "\n".join(lines))
    yield "R1", [electricity], {f"cluster_{k}": splits[v] for k, v in years.items()}


def test_calendar_export_rejects_changed_table_rows_splits_and_bundles(tmp_path):
    from hegel_dual.stage0.arena_a_parsers import parse_arena_a
    from hegel_dual.stage0.k0_admission import _table_hash
    from hegel_dual.stage0.run_k0_2_arena_a import _summarize

    rank, paths, bundles = next(_calendar_archives(tmp_path))
    rows = tuple(parse_arena_a(rank, {p.name: p for p in paths})["measurements"])
    arena = _archive_fixture(rank, paths, bundles, {})
    arena["sources"][rank].update(_summarize(rank, rows, bundles), table_sha256=_table_hash(rows))
    path = tmp_path / v2_manifest.ELIGIBILITY_MASKS_FILE
    for key in ("table_sha256", "rows", "splits", "bundles"):
        edited = deepcopy(arena)
        source = edited["sources"][rank]
        if key == "splits":
            source[key]["Eval"]["rows"] += 1
        elif key == "bundles":
            source[key]["0:2016"] = "D1"
        else:
            source[key] = 1 if key == "rows" else "0" * 64
        with pytest.raises(ValueError, match="K0-2 admission"):
            v2_manifest.export_k0_2_eligibility_masks(tmp_path, path, screening=edited)
        assert not path.exists()


def test_calendar_admission_export_and_blind_manifest_replay(tmp_path, monkeypatch):
    from hegel_dual.stage0 import arena_a_parsers
    from hegel_dual.stage0.k0_admission import _table_hash
    from hegel_dual.stage0.run_k0_2_arena_a import _summarize

    panel, prior = v2_manifest, v2_manifest.prior
    arena, _, other_rows, _ = _synthetic_build_inputs(tmp_path, monkeypatch)
    expected = {}
    for rank, paths, bundles in _calendar_archives(tmp_path):
        rows = tuple(arena_a_parsers.parse_arena_a(rank, {p.name: p for p in paths})["measurements"])
        source = _archive_fixture(rank, paths, bundles, {})["sources"][rank]
        source.update(_summarize(rank, rows, bundles), table_sha256=_table_hash(rows))
        arena["sources"][rank] = source
        expected[rank] = {}
        for row in rows:
            day = census._target_day(rank, row.fields).isoformat()
            expected[rank].setdefault(row.unit_id, []).append(day)
    assert expected["7"]["S00"][0] == "2013-02-05"
    assert all(dates[0].endswith("-10-16") for dates in expected["8"].values())
    assert all(dates[0].endswith("-01-04") for dates in expected["R1"].values())
    monkeypatch.setitem(prior._INPUTS, prior._A, panel._digest(arena))
    (tmp_path / prior._A).write_bytes(panel.canonical_json(arena))
    path = tmp_path / panel.ELIGIBILITY_MASKS_FILE
    exported = panel.export_k0_2_eligibility_masks(tmp_path, path)
    raw = path.read_bytes()
    assert raw == panel.canonical_json(exported) and path.stat().st_mode & 0o777 == 0o600
    assert exported == dict(protocol_version="v2.0", source_screening_sha256=panel._digest(arena),
                            raw_archive_sha256s={r: {a["receipt"]["url"]: a["receipt"]["sha256"]
                                                     for a in arena["sources"][r]["assets"]}
                                                for r in expected},
                            masks=expected, masks_sha256=panel._digest(expected))
    anchor = panel._digest(exported)
    assert panel.load_v2_eligibility_masks(path, arena, expected_masks_sha256=anchor) == exported
    with pytest.raises(FileExistsError):
        panel.export_k0_2_eligibility_masks(tmp_path, path, screening=arena)
    assert path.read_bytes() == raw

    original, read = census._screened, census._cell

    def screened(root, data, rank, phase, *, lag_predecessors=None):
        if rank in expected:
            return original(root, data, rank, phase, lag_predecessors=lag_predecessors)
        assert phase == "identities"
        rows = [r for r in other_rows if r[0] == rank]
        if rank == "6":
            lag_predecessors.update({r: (*r[:-1], r[-1] - 1) for r in rows})
        return rows

    def protected(line, index, delimiter=b","):
        if delimiter == b";" and line.startswith((b'"2011-', b'"2014-')):
            assert index == 0, "protected Electricity response"
        if line.startswith((b"2013,", b"2016,", b"1980-", b"1981-", b"2010-", b"2011-")):
            assert index != 4, "protected Beijing or CAMELS response"
        return read(line, index, delimiter)

    monkeypatch.setattr(census, "_cell", protected)
    monkeypatch.setattr(census, "_screened", screened)
    monkeypatch.setattr(arena_a_parsers, "parse_arena_a", lambda *_: pytest.fail("admission replay"))
    with monkeypatch.context() as freeze:
        freeze.setattr(census, "_field", lambda *_: pytest.fail("measurement during manifest build"))
        manifest = panel.freeze_v2_panel_manifest(tmp_path, expected_masks_sha256=anchor)
        assert manifest == panel.verify_v2_panel_manifest(tmp_path)
    assert manifest["eligibility_masks_file_sha256"] == manifest["eligibility_masks_sha256"] == anchor
    assert manifest["power_audit"]["verdict"] == "PASS"
    interleaved = next(case for case in manifest["power_audit"]["cases"] if case["project_rank"] == "R1")
    assert interleaved["calendar_predecessors"].keys() == interleaved["block_rows"].keys()
    with _synthetic_writer(tmp_path) as writer:
        writer.register_v2_schedules(manifest["power_audit"])
        descriptor, design = _synthetic_contract(writer.experiment_id, interleaved, False)
        writer.allocate(descriptor, design=design)
    frozen = manifest["arena_a"]
    for rank in expected:
        source = frozen["sources"][rank]
        assert source["eligible_dates"] == expected[rank]
        for phase in ("identities", "strata", "design", "reserved", "evidence"):
            projection = census._screened(tmp_path, frozen, rank, phase)
            if phase == "identities":
                assert len(projection) == source["rows"]
            elif phase == "reserved" and rank == "R1":
                assert not projection
            else:
                assert projection
            dates = source.pop("eligible_dates")
            with pytest.raises(ValueError, match="eligibility mask"):
                census._screened(tmp_path, frozen, rank, phase)
            source["eligible_dates"] = dates
            days = next(iter(dates.values()))
            first, days[0] = days[0], "1900-01-01"
            with pytest.raises(ValueError, match="eligibility mask"):
                census._screened(tmp_path, frozen, rank, phase)
            days[0] = first

    monkeypatch.setattr(census, "_field", lambda *_: pytest.fail("response during invalid replay"))
    with pytest.raises(ValueError, match="eligibility mask"):
        panel._build(tmp_path, tmp_path / "absent.json", expected_masks_sha256=anchor)
    for field in ("source_screening_sha256", "masks_sha256", "raw_archive_sha256s", "masks", "rehashed"):
        altered = deepcopy(exported)
        if field == "raw_archive_sha256s":
            altered[field]["7"]["beijing_aq.zip"] = "0" * 64
        elif field in ("masks", "rehashed"):
            altered["masks"]["7"]["S00"][0] = "2013-02-03"
            if field == "rehashed":
                altered["masks_sha256"] = panel._digest(altered["masks"])
        else:
            altered[field] = "0" * 64
        wrong = tmp_path / f"{field}.json"
        wrong.write_bytes(panel.canonical_json(altered))
        # Even a matching file digest cannot excuse invalid internal provenance.
        pin = anchor if field == "rehashed" else panel._digest(altered)
        with pytest.raises(ValueError, match="eligibility mask"):
            panel._build(tmp_path, wrong, expected_masks_sha256=pin)
    splits = arena["sources"]["7"]["splits"]
    splits["Eval"]["challenge"] += 1
    splits["Eval"]["core"] -= 1
    with pytest.raises(ValueError, match="eligibility mask"):
        panel._build(tmp_path, expected_masks_sha256=anchor)
    splits["Eval"]["challenge"] -= 1
    splits["Eval"]["core"] += 1
    splits["D1"]["rows"] -= 1
    splits["D2"]["rows"] += 1
    with pytest.raises(ValueError, match="eligibility mask"):
        panel._build(tmp_path, expected_masks_sha256=anchor)


def test_reserved_beijing_uses_only_previous_temperature(tmp_path, monkeypatch):
    from io import BytesIO

    path, nested = tmp_path / "beijing_aq.zip", BytesIO()
    rows = ["year,month,day,hour,PM2.5,TEMP,station"]
    rows.extend(f"2016,1,{1+h//24},{h%24},secret,{h},S00" for h in range(97))
    with ZipFile(nested, "w") as archive:
        archive.writestr("PRSA_Data_S00_2016.csv", "\n".join(rows))
    with ZipFile(path, "w") as archive:
        archive.writestr("PRSA2017_Data_20130301-20170228.zip", nested.getvalue())
    arena = _archive_fixture("7", [path], {"0:2016": "Eval"}, {"Eval": 3})
    _set_test_mask(arena["sources"]["7"], {"S00": ["2016-01-03", "2016-01-04", "2016-01-05"]})
    read = census._cell

    def guarded(line, index):
        assert index != 4, "PM2.5 access"
        return read(line, index)

    monkeypatch.setattr(census, "_cell", guarded)
    assert [x for _, x in census._screened(tmp_path, arena, "7", "reserved")] == [24, 48, 72]
    assert not census._screened(tmp_path, arena, "7", "evidence")
    source = arena["sources"]["7"]
    source.update(rows=2, splits={"Eval": {"rows": 2}})
    with pytest.raises(ValueError, match="eligibility mask"):
        census._screened(tmp_path, arena, "7", "identities")
    _set_test_mask(source, {"S00": ["2016-01-03", "2016-01-05"]})
    assert [x for _, x in census._screened(tmp_path, arena, "7", "reserved")] == [24, 72]


def test_reserved_electricity_never_derives_daily_loads(tmp_path, monkeypatch):
    from datetime import datetime, timedelta

    path = tmp_path / "electricity.zip"
    lines = [";" + ";".join(f"M{i:02}" for i in range(16))]
    for i in range(1, 4*96+1):
        stamp = datetime(2014, 1, 1) + timedelta(minutes=i*15)
        lines.append(f'"{stamp}"' + ";secret"*16)
    with ZipFile(path, "w") as archive:
        archive.writestr("LD2011_2014.txt", "\n".join(lines))
    arena = _archive_fixture("R1", [path], {f"cluster_{i}": "Eval" for i in range(3, 7)}, {"Eval": 12})
    _set_test_mask(arena["sources"]["R1"], {
        f"M{i:02}": ["2014-01-02", "2014-01-03", "2014-01-04"] for i in range(3, 7)})
    monkeypatch.setattr(census, "_daily_peak", lambda *_: pytest.fail("protected load"))
    assert len(census._screened(tmp_path, arena, "R1", "identities")) == 12
    assert not census._screened(tmp_path, arena, "R1", "reserved")
    assert not census._screened(tmp_path, arena, "R1", "evidence")


def test_dual_evaluation_replays_both_receipt_types_and_isolates_diagnostics(
        tmp_path, monkeypatch, v2_planned_pairs, v2_kernel, v2_synthetic_asts, v2_transition_asts):
    manifest, kwargs = _release(tmp_path, monkeypatch)
    # Enforce the gate after prior target settlements have been removed.
    a, measurements = _three_point_measurements(("8", "3", "5", "1"))
    manifest["arena_a"] = a
    monkeypatch.setattr(v2_manifest, "INPUT_ROOT", tmp_path)
    _install_synthetic_measurements(monkeypatch, measurements)
    physical = _physical_test_plan(tmp_path, a)
    pairs = v2_planned_pairs
    inventory = tuple(d for goal in v2_synthetic_asts.values() for d in _formal_demands(goal, v2_kernel)
                      if d.trace.rule == "DROP_HYP")
    reserved = [(inspector._Origin(_B_MODULE, "Eval", name, "reserved", name, "test"),
                 _B_IMPORTS, formal._reserved_candidate(v2_transition_asts[name]))
                for name in ("predGuard", "tailGuard")]
    joins = []
    planned = formal.plan_v2_formal_pairs(inventory, v2_kernel, audit=joins)
    assert planned == pairs
    proofs = census._Plan(inventory, planned, tuple(reserved), tuple(joins))
    monkeypatch.setattr(census, "_prepare_plans", lambda _: nullcontext((physical, proofs, v2_kernel)))
    result = census.run_v2_one_shot_census(**kwargs)
    events = _events(kwargs)
    assert result["a_status"] == result["b_status"] == "COMPLETED", events[-1]
    assert census._passes_v2(result["arena_a"])
    assert result["arena_b"]["opportunities_total"] > 0
    logged = [e for e in events if e["record_type"] == "formal_join"]
    assert [e["candidate_id"] for e in logged] == [j["candidate_id"] for j in joins]
    assert any(e["rejection_reason"] and not e["accepted"] for e in logged)
    assert all(e["phase"] == "PLANNING" for e in logged)
    summary, = [e["rows"] for e in events if e["record_type"] == "per_family_rule_accounting"]
    assert len(summary) == len(formal.V2_PROPER_IMPORTS) * len(formal_maps.BATTERIES_RULES)
    for row in summary:
        scoped = [e for e in logged if (e["family"], e["rule_kind"]) == (row["family"], row["rule_kind"])]
        assert row["joinable_pairs"] == len(scoped)
        assert row["accepted_maps"] == sum(e["accepted"] for e in scoped)
        assert row["accepted_maps"] >= row["source_denials"] >= row["verified_exclusions"]
    assert sum(r["verified_exclusions"] for r in summary) == sum(
        e["phase"] == "arena_b" and e["record_type"] == "verified_exclusion" for e in events)
    assert sum(r["source_denials"] for r in summary) == sum(
        e["phase"] == "arena_b" and e["record_type"] == "source_settled" for e in events)
    assert result["arena_b"]["transition_candidates"] == 0  # Two uses from just one family.
    assert result["verdict"] == "HOLD"
    controls = result["diagnostic_controls"]
    assert controls["counts_toward_k0_minima"] is False and controls["option_1"]["3"]["breaches"] > 0
    assert set(controls["option_1"]) == set(controls["option_2"]) == set(a["selected"])
    assert len([e for e in events if e["record_type"] == "diagnostic_controls"]) == 1
    for arena in ("arena_a", "arena_b"):
        ledger, = [e for e in events if e["record_type"] == "semantic_ledger" and e["phase"] == arena]
        assert len(ledger["primary"]) == result[arena]["opportunities_total"]
        for row in ledger["primary"]:
            assert row["source_settled_seq"] < row["target_lookup_seq"]
            assert events[row["source_settled_seq"]-1]["record_type"] == "source_settled"
            assert events[row["target_lookup_seq"]-1]["record_type"] == "target_lookup"
    for event in events:
        if event["record_type"] == "witness_provenance":
            for link in event["records"].values():
                assert v2_manifest.row_view(link[3]) == v2_manifest.K0_C0_WITNESS_VIEW


def test_authorization_replacement_during_manifest_verification_cannot_take_slot(tmp_path, monkeypatch):
    manifest, kwargs = _release(tmp_path, monkeypatch)

    def swap(_):
        kwargs["authorization_path"].write_text("{}")
        return manifest

    monkeypatch.setattr(v2_manifest, "verify_v2_panel_manifest", swap)
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["reason"] == "RELEASE_AUTHORIZATION_REQUIRED"
    assert not _slot(kwargs).exists()


def test_incomplete_result_is_unscored_even_when_first_arena_missed(tmp_path, monkeypatch):
    _, kwargs = _release(tmp_path, monkeypatch)
    monkeypatch.setattr(census, "_evaluate_a", lambda run, *_: (_gate(False, run), {}))
    monkeypatch.setattr(census, "_evaluate_b", lambda *_: {})
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["verdict"] == "HOLD" and result["reason"] == "CENSUS_ABORTED"
    assert result["a_status"] == "COMPLETED" and result["b_status"] == "UNSCORED"
    assert _slot(kwargs).exists() and _events(kwargs)[-1]["record_type"] == "abort"


def test_physical_commitment_mutation_after_seal_is_an_integrity_fault(tmp_path, monkeypatch):
    _, kwargs = _release(tmp_path, monkeypatch)
    physical = census._Plan(({"claim": "original"},), (), ())
    formal_plan = census._Plan((), (), ())
    monkeypatch.setattr(census, "_prepare_plans", lambda _: nullcontext((physical, formal_plan, None)))

    def tamper(run, plan):
        plan.inventory[0]["claim"] = "changed"
        return _gate(True, run), {}

    monkeypatch.setattr(census, "_evaluate_a", tamper)
    report = census.run_v2_one_shot_census(**kwargs)
    assert report["verdict"] == "HOLD" and report["a_status"] == report["b_status"] == "UNSCORED"
    assert _slot(kwargs).exists()
    assert _events(kwargs)[1]["demands"][0]["claim"] == "original"


def test_linked_sandia_view_retains_sweep_and_original_row_at_repeated_voltage(tmp_path, monkeypatch):
    db = tmp_path / "AnonDB.csv"
    db.write_text("Mod_ID,Make,Model,Cell_Wafer_Type\n1,M,A,mono\n2,M,B,mono\n3,M,C,poly\n",
                  encoding="utf-8-sig")
    path = tmp_path / "IV.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("IV/1_cal.csv", ",V,I\n0,0,0\n1,4,0\n")
        for suffix in ("one", "two"):
            archive.writestr(f"IV/2_{suffix}.csv", ",V,I\nfirst,1,0\nsecond,1,1\n")
        archive.writestr("IV/3_reserved.csv", ",V,I\neval1,0,protected\neval2,4,protected\n")
    splits = {"M_A": "Cal", "M_B": "D1", "M_C": "Eval"}
    arena = _archive_fixture("1", [db, path], splits, {"Cal": 2, "D1": 4, "Eval": 2})
    assets = census._assets(tmp_path, arena["sources"]["1"])
    with pytest.raises(ValueError, match="explicit 'r'"):
        assets["AnonDB.csv"].open(encoding="utf-8-sig")
    reads = []
    cell = census._cell

    def monitor(line, index):
        if index == 2:
            reads.append(line)
            assert not line.startswith(b"eval")
        return cell(line, index)

    monkeypatch.setattr(census, "_cell", monitor)
    positions = list(census._sweep_positions(assets, splits))
    assert [(mod, v) for mod, v, _ in positions[2:6]] == [("2", 1)]*4
    assert [p for _, _, p in positions[2:6]] == [
        (f"IV/2_{suffix}.csv", index, row) for suffix in ("one", "two")
        for index, row in enumerate(("first", "second"))]
    assert len(census._screened(tmp_path, arena, "1", "identities")) == 8
    assert census._screened(tmp_path, arena, "1", "strata")
    assert [x for _, x in census._screened(tmp_path, arena, "1", "reserved")] == [0, 4]
    assert not reads
    evidence = census._screened(tmp_path, arena, "1", "evidence")
    assert evidence and len(reads) == len(evidence)
    assert all(row.client_id == "M_B" for _, row in evidence)


def test_fan_claim_rejects_axis_expressions_and_same_window_at_api_boundary():
    spec = models.ARENA_A_V2_SPECS["6"]
    scope = replace(_model_claim().population, condition_filter=(("wconfid", "1"),))
    fan = _model_claim(project_id="6", population=scope, covariate=spec.covariate, response=spec.response,
                       covariate_unit=spec.covariate_unit, response_unit=spec.response_unit,
                       response_time_index=spec.response_time_index)
    assert fan.authorized()
    for covariate in ("x", "y", "z", "(x, y, z)", "sqrt(x*x + y*y + z*z)", ("x", "y", "z")):
        with pytest.raises(ValueError):
            replace(fan, covariate=covariate)
    with pytest.raises(ValueError):
        replace(fan, response_time_index="same_window")
    # Bypass construction to exercise the independent authorization check.
    object.__setattr__(fan, "covariate", "(x, y, z)")
    assert not fan.authorized()


@pytest.mark.parametrize("rank,field,values", [
    ("1", "Cell_Wafer_Type", ("mono", "poly")),
    ("4", "cooler", ("3", "20")),
    ("4", "valve", ("100", "90")),
    ("4", "pump_leak", ("0", "1")),
    ("4", "accumulator", ("130", "115")),
    ("5", "gas_class", ("1", "2")),
    ("6", "wconfid", ("0", "1")),
    ("7", "Station_Cluster", ("A", "B")),
    ("7", "Year", ("2015", "2016")),
])
def test_direct_project_denial_cannot_pool_distinct_strata(rank, field, values):
    spec = models.ARENA_A_V2_SPECS[rank]
    base = _model_claim().population
    fixed = tuple((key, "1") for key in spec.condition_fields if key != field)
    incomplete = replace(base, condition_filter=fixed)
    rows = [replace(row, project_id=rank, x=1, conditions=(*fixed, (field, value)),
                    covariate_unit=spec.covariate_unit, response_unit=spec.response_unit)
            for row, value in zip(_model_rows((0, 2)), values)]
    index = {row.row_id: row for row in rows}
    mixed = models.FarkasCertificate(tuple(index), (Fraction(1), Fraction(1)), "REPEATED_X")
    for row in rows:
        claim = _model_claim("CONSTANT", project_id=rank, covariate=spec.covariate, response=spec.response,
                             population=replace(base, condition_filter=row.conditions),
                             covariate_unit=spec.covariate_unit, response_unit=spec.response_unit,
                             response_time_index=spec.response_time_index)
        assert claim.authorized() and models.find_farkas_certificate(claim, rows) is None
        with pytest.raises(ValueError, match=field):
            replace(claim, population=incomplete)
        object.__setattr__(claim, "population", incomplete)
        assert not claim.authorized() and models.find_farkas_certificate(claim, rows) is None
        assert not models.verify_farkas_certificate(claim, mixed, index)["verified"]
        blank = replace(base)
        object.__setattr__(blank, "condition_filter", (*fixed, (field, " ")))
        object.__setattr__(claim, "population", blank)
        assert not claim.authorized()


@pytest.mark.parametrize("rank", models.ARENA_A_V2_SPECS)
def test_project_claim_requires_correct_physical_dimensions(rank):
    spec = models.ARENA_A_V2_SPECS[rank]
    scope = replace(_model_claim().population, condition_filter=tuple((k, "1") for k in spec.condition_fields))
    claim = _model_claim(project_id=rank, population=scope, covariate=spec.covariate, response=spec.response,
                         covariate_unit=spec.covariate_unit, response_unit=spec.response_unit,
                         response_time_index=spec.response_time_index)
    assert claim.authorized()
    for name, unit in (("covariate_unit", "A" if rank == "1" else "V"),
                       ("response_unit", "V" if rank == "1" else "A")):
        with pytest.raises(ValueError, match="dimensionally"):
            replace(claim, **{name: unit})
        forged = replace(claim)
        object.__setattr__(forged, name, unit)
        assert not forged.authorized()


def test_exact_certificate_rejects_reused_index_for_different_project_split_view_or_units():
    claim, rows = _model_claim(), _model_rows()
    cert = models.find_farkas_certificate(claim, rows)
    index = {r.row_id: r for r in rows}

    def rejected(q, records):
        assert not models.verify_farkas_certificate(q, cert, records)["verified"]
        assert models.source_model_refutation(q, cert, records, "context") is None

    rejected(replace(claim, project_id="other"), index)
    rejected(replace(claim, population=replace(claim.population, split="D2")), index)
    for changes in (dict(project_id="other"), dict(split="D2"),
                    dict(evidence_view_id=v2_manifest.CONFIRMATION_STAT_VIEW),
                    dict(covariate_unit="mV"), dict(response_unit="mA")):
        rejected(claim, {**index, "r1": replace(index["r1"], **changes)})
    with pytest.raises(ValueError):
        replace(index["r1"], transform_digest="")
    object.__setattr__(index["r1"], "transform_digest", "")
    rejected(claim, index)


def _check_cached_endpoint_versions(state, issue):
    """Publish a genuine denial, then branch the two projections from the same paid cache."""
    pair = PairedExecution(CoreState(state.claims, state.contexts))
    denial = state.evidence[0].receipt
    settlement = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", denial.claim_id),
                             ObservationRecord(receipt=denial), "source")
    pair.compare()
    assert settlement.verdict == "T_MINUS_C0"
    receipt = issue(pair.state, settlement.evidence_id)
    assert receipt.verified and receipt.witness_id == settlement.evidence_id
    action = ActionTuple("REUSE_WITNESS", receipt.claim_id, receipt.witness_id, receipt.receipt_id)

    def commit(obs, token, expected):
        event = pair.commit(action, obs, token)
        pair.compare()
        assert event == pair.flat.log_tbl[len(pair.state.audit)-1]
        assert (event.verdict, event.charged) == expected

    commit(ObservationRecord(receipt=receipt), "paid", ("T_MINUS_C0", 2))
    assert engine.certified_map(pair.state, action) == receipt and pair.flat.maps_tbl
    commit(ObservationRecord(), "reuse", ("T_MINUS_C0", 1))
    paid, flat = pair.state, pair.flat
    deleted, missing = replace(paid, contexts=()), replace(flat, contexts_tbl={})
    updated = engine.update_context(deleted, "panel", "new")
    tables = flat_update_context(missing, "panel", "new")
    pair.compare(updated, tables)
    assert not updated.contexts and not tables.contexts_tbl
    assert not updated.cached_maps and not tables.maps_tbl
    assert len(updated.evidence) == len(tables.evidence_tbl) == 3
    assert all(e.status == tables.evidence_tbl[e.evidence_id].status == EvidenceStatus.STALE
               for e in updated.evidence)
    branches = []
    for endpoint in paid.claims:
        remaining = tuple(c for c in paid.claims if c != endpoint)
        branches.append((replace(paid, claims=remaining),
                         replace(flat, claims_tbl={c.claim_id: c for c in remaining})))
        updated = replace(endpoint, claim_version="v2")
        claims = tuple(updated if c == endpoint else c for c in paid.claims)
        for external in ((), ((f"claim:{endpoint.claim_id}", "v1"),)):
            branches.append((replace(paid, claims=claims, external_versions=external),
                             replace(flat, claims_tbl={c.claim_id: c for c in claims},
                                     versions_tbl=dict(external))))
    for key in (settlement.evidence_id, *(f"claim:{c.claim_id}" for c in paid.claims)):
        branches.append((replace(paid, revoked=(key,)), replace(flat, revoked=(key,))))
    branches.append((deleted, missing))
    changed_context = ContextRecord("panel", "different")
    branches.append((replace(paid, contexts=(changed_context,)),
                     replace(flat, contexts_tbl={"panel": changed_context})))
    for state, tables in branches:
        assert engine.certified_map(state, action) is None
        for observation in (ObservationRecord(), ObservationRecord(receipt=receipt)):
            pair.state, pair.flat = state, tables
            pair.compare()
            commit(observation, "expired", ("TRANSPORT_REFUSED", 2))
            assert not pair.state.cached_maps and not pair.flat.maps_tbl
            assert len(pair.state.evidence) == len(paid.evidence) == 3
            if not state.contexts or denial.claim_id not in tables.claims_tbl:
                assert pair.state.evidence[0].status == EvidenceStatus.STALE
            for derived in pair.state.evidence[1:]:
                assert derived.status == pair.flat.evidence_tbl[derived.evidence_id].status == EvidenceStatus.STALE


def test_model_exclusion_binds_both_claim_versions_and_requires_both_claims():
    mapping = _model_map(_model_claim(), _model_claim("AFFINE"))
    rows = _model_rows()
    index = {r.row_id: r for r in rows}
    cert = models.find_farkas_certificate(mapping.source, rows)
    denial = models.source_model_refutation(mapping.source, cert, index, "context")
    state = _model_state(mapping, denial)

    def exclusion(claims):
        return models.target_model_exclusion(mapping, replace(state, claims=claims), "exact", cert, index)

    original = exclusion(state.claims)
    assert original is not None
    _check_cached_endpoint_versions(state, lambda s, eid: models.target_model_exclusion(
        mapping, s, eid, cert, index))
    for i in range(2):
        claims = list(state.claims)
        claims[i] = replace(claims[i], claim_version="v2")
        assert exclusion(tuple(claims)).receipt_id != original.receipt_id
        assert exclusion((state.claims[i],)) is None


def test_statistical_blocks_exclude_all_reserved_and_twin_owners_and_ignore_table_outcomes():
    arena, rows = _abstract_allocations()
    excluded = {(item["group"], item["client"])
                for kind in ("transition_clients", "impossible_twins", "resolvable_twins")
                for item in arena[kind]}
    assert excluded
    audit = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                              randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    assert len(audit["cases"]) == 20 and audit["verdict"] == "PASS"
    for case in audit["cases"]:
        assert "table_sha256" not in case["population_scope"]
        for block in case["block_rows"].values():
            for rank, split, client, unit, i in block:
                assert (rank, client) not in excluded
                assert arena["sources"][rank]["bundles"][client] == split
    for source in arena["sources"].values():
        source.update(table_sha256="0"*64, responses=["changed"])
    replay = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                               randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    assert replay == audit
    with pytest.raises(ValueError, match="row owner"):
        v2_manifest.compute_v2_power_plan(arena_a=arena, rows=[(*rows[0][:2], "unassigned", *rows[0][3:])])


def _archive_power_replay(root, fixture):
    rank, = fixture["selected"]
    arena, rows = _abstract_allocations()
    arena["sources"][rank] = fixture["sources"][rank]
    v2_manifest.prior._assign("A", arena)
    rows = [row for row in rows if row[0] != rank] + list(census._row_identities(root, fixture))
    audit = v2_manifest.compute_v2_power_plan(arena_a=arena, rows=rows,
                                              randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    assert audit["verdict"] == "PASS" and len(audit["cases"]) == 20
    assert any(case["project_rank"] == rank for case in audit["cases"])
    return audit


def test_hydraulic_archived_response_byte_preserves_all_reveal_permutations(tmp_path):
    path = tmp_path / "hydraulic.zip"
    splits = ("D1", "D1", "D2", "D2", "Eval", "Eval")
    labels = {json.dumps([100, 100, 0, i]): split for i, split in enumerate(splits)}
    profile = "".join(f"100 100 0 {i} 0\n" * 100 for i in range(len(splits)))

    def replay(response):
        with ZipFile(path, "w") as archive:
            archive.writestr(ZipInfo("profile.txt"), profile)
            archive.writestr(ZipInfo("TS1.txt"), "1 " * 59 + response + "\n" + ("1 " * 59 + "3\n") * 599)
        fixture = _archive_fixture("4", [path], labels, {"D1": 200, "D2": 200, "Eval": 200})
        return sha256(path.read_bytes()).digest(), _archive_power_replay(tmp_path, fixture)

    h1, original = replay("3")
    h2, changed = replay("4")
    assert h1 != h2 and original == changed


def _physical_test_plan(root, arena):
    return census._physical_plan(arena, census._authorized_designs(root, arena))


def _check_a_permutations(arena, plan):
    from types import SimpleNamespace

    shuffled = list(plan.pairs)
    random.Random(342).shuffle(shuffled)
    outcomes = []
    for pairs in (plan.pairs, plan.pairs[::-1], tuple(shuffled)):
        events = []

        def write(kind, **details):
            events.append((kind, details))
            return len(events)

        run = SimpleNamespace(manifest={"arena_a": arena}, digest="a"*64,
                              settled_targets=set(), sync=lambda: None, write=write)
        totals, controls = census._evaluate_a(run, replace(plan, pairs=pairs))
        verdict = "CENSUS_PASS" if census._passes_v2(totals) else "HOLD"
        outcomes.append((totals, verdict, events, controls))
    assert outcomes[0] == outcomes[1] == outcomes[2]
    return outcomes[0]


def test_arena_a_singleton_denials_are_hard_but_never_primary(tmp_path, monkeypatch):
    arena, data = _synthetic_measurements(("8", "3", "5", "4", "1"))
    monkeypatch.setattr(v2_manifest, "INPUT_ROOT", tmp_path)
    _install_synthetic_measurements(monkeypatch, data)
    plan = _physical_test_plan(tmp_path, arena)
    assert not plan.pairs and all(d.demand_role == "LOCAL_SOURCE" for d in plan.inventory)
    totals, verdict, events, controls = _check_a_permutations(arena, plan)
    assert totals["opportunities_total"] == 0 and verdict == "HOLD"
    assert totals["per_rule_kind"] == {} and totals["transition_candidates"] == 1
    denials = [e for kind, e in events if kind == "family_independent_denial"]
    assert len(denials) == controls["family_independent_denials"] == 10
    for e in denials:
        assert e["witness"].certificate_kind == "REPEATED_X"
        assert e["denial"].verified and e["denial"].status == EvidenceStatus.T_MINUS_C0
        assert e["counts_toward_k0_minima"] is False
        assert {ref[3][2] for ref in e["records"].values()} == {e["source_origin"].client}
    assert not any(k in ("verified_exclusion", "origin_ledger") for k, _ in events)


def test_arena_a_three_point_gate_and_provenance_invariant(tmp_path, monkeypatch):
    arena, data = _three_point_measurements(("8", "3", "5", "1"))
    _install_synthetic_measurements(monkeypatch, data)
    plan = _physical_test_plan(tmp_path, arena)
    for pair in plan.pairs:
        a, b = pair.source, pair.target
        assert a.origin.client != b.origin.client
        assert a.demand_role == "LOCAL_SOURCE" and b.demand_role == "POOLED_TARGET"
        assert a.claim.population.member_clients == {a.origin.client}
        assert a.claim.population.param_sharing == "CLIENT_LOCAL"
        assert b.claim.population.member_clients == {"c1", "c2"}
        assert b.claim.population.param_sharing == "SHARED_POOLED"
        assert b.trace["rule"] == "CLIENT_POOLED_TARGET_DEMAND"
        assert b.trace["target_client"] == b.origin.client and b.trace["target_row_count"] >= 3
        assert b.trace["target_distinct_x"] == 3 and b.trace["target_x_span"] == b.claim.guard
        assert len(b.trace["target_design_digest"]) == 64 and pair.proof["verified"]
    totals, verdict, events, controls = _check_a_permutations(arena, plan)
    assert totals["opportunities_total"] >= 10 and verdict == "CENSUS_PASS"
    assert totals["distinct_groups"] >= 3 and totals["transition_candidates"] == 1
    assert totals["per_rule_kind"] == {"FAMILY_RESTRICTION": totals["opportunities_total"]}
    assert controls["family_independent_denials"] == 0
    owners = {event["order"]: {ref[3][2] for ref in event["records"].values()}
              for k, event in events if k == "witness_provenance"}
    for kind, event in events:
        if kind == "source_settled":
            assert owners[event["order"]] == {event["source_origin"].client}
            assert event["witness"].certificate_kind != "REPEATED_X"


def test_target_only_violation_cannot_be_a_source_witness(tmp_path, monkeypatch):
    arena, data = _three_point_measurements(("3",))
    for row in data["3"]:
        if row.group_id == "c1":
            row.fields["Compressive_Strength"] = "0"
    _install_synthetic_measurements(monkeypatch, data)
    plan = _physical_test_plan(tmp_path, arena)
    pairs = tuple(p for p in plan.pairs if p.source.origin.client == "c1")
    assert pairs
    totals, _, events, _ = _check_a_permutations(arena, replace(plan, pairs=pairs))
    assert not totals["opportunities_total"]
    assert sum(k == "no_source_witness" for k, _ in events) == len(pairs)
    assert _check_a_permutations(arena, plan)[0]["opportunities_total"] > 0


def test_duplicated_pool_and_forged_client_justification_are_ineligible(tmp_path, monkeypatch):
    arena, data = _three_point_measurements(("3",))
    _install_synthetic_measurements(monkeypatch, data)
    plan = _physical_test_plan(tmp_path, arena)
    pair = next(p for p in plan.pairs if p.source.claim.model_family == "CONVEX"
                and p.target.claim.model_family == "AFFINE")
    pooled = next(d for d in plan.inventory if d.origin == pair.source.origin
                  and d.claim.model_family == "CONVEX" and d.demand_role == "POOLED_TARGET")
    duplicate = replace(pair, source=pooled)
    assert duplicate.mapping.verify()
    forged = replace(pair.target, trace=dict(pair.target.trace, target_design_digest="0"*64))
    altered = replace(plan, inventory=(*plan.inventory, forged), pairs=(duplicate, replace(pair, target=forged)))
    totals, _, events, _ = _check_a_permutations(arena, altered)
    assert not totals["opportunities_total"] and sum(k == "ineligible_physical_pair" for k, _ in events) == 2


@pytest.mark.parametrize("rank", ("4", "7"))
def test_client_identifying_strata_abstain(rank):
    arena, _ = _synthetic_measurements((rank,))
    fields = models.ARENA_A_V2_SPECS[rank].condition_fields
    designs = {(rank, client, tuple((k, client) for k in fields)): (1, 2, 3) for client in ("c1", "c2")}
    plan = census._physical_plan(arena, designs)
    assert plan.inventory and not plan.pairs
    assert all(d.demand_role == "LOCAL_SOURCE" for d in plan.inventory)


def test_gas_eval_mutation_preserves_reveals_capped_denial_and_local_gate(tmp_path, monkeypatch):
    path = tmp_path / "gas_drift.zip"
    labels = {str(i): "D1" if i < 3 else "D2" if i < 7 else "Eval" for i in range(1, 11)}
    features = "".join(f" {j}:0" for j in range(2, 129))
    decode = census._gas_response

    def d1_only(line):
        assert line.startswith(b"1;"), "protected response decoded"
        return decode(line)

    monkeypatch.setattr(census, "_gas_response", d1_only)
    monkeypatch.setattr(v2_manifest, "INPUT_ROOT", tmp_path)

    def replay(eval_response):
        with ZipFile(path, "w") as archive:
            for batch in range(1, 11):
                lines = []
                for i in range(500 if batch < 3 else 50):
                    # The sole D1 outlier is inside the structural 256-row cap.
                    y = "100" if (batch, i) == (1, 1) else "3"
                    if (batch, i) == (7, 0):
                        y = eval_response
                    lines.append(f"{1 if batch < 3 else 2};{500*(batch-1)+i+1} 1:{y}{features}\n")
                archive.writestr(ZipInfo(f"batch{batch}.dat"), "".join(lines))
        arena = _archive_fixture("5", [path], labels, {"D1": 1000, "D2": 200, "Eval": 200})
        audit = _archive_power_replay(tmp_path, arena)
        arena["unmodified"] = [c for c in arena["unmodified"] if c["split"] == "D1"]
        plan = _physical_test_plan(tmp_path, arena)
        claim = next(d.claim for d in plan.inventory if d.claim.model_family == "NONDECREASING")
        evidence = census._screened(tmp_path, arena, "5", "evidence")
        for ref, row in evidence:
            assert row.row_id == census.canonical_semantic_hash(("v2_row", *ref[3]))
            assert row.transform_digest == census.canonical_semantic_hash(ref)
        records = [row for _, row in evidence]
        sample = models._capped_witness_sample(records, census._MAX_RECORDS)
        assert len(records) == 500 and len(sample) == 256
        cert = models.find_farkas_certificate(claim, records)
        assert cert and cert.certificate_kind == "NONDECREASING"
        assert {row.y for row in sample if row.row_id in cert.row_ids} == {3, 100}
        totals, verdict, events, _ = _check_a_permutations(arena, plan)
        assert totals["opportunities_total"] > 0
        gate = totals, verdict, [e["incidence"] for k, e in events if k == "origin_ledger"]
        return records[0].transform_digest, (audit, [(r.row_id, r.x, r.y) for r in sample], cert, gate)

    provenance, original = replay("3")
    changed_provenance, changed = replay("4")
    assert provenance != changed_provenance and original == changed


@pytest.mark.parametrize("rank", tuple(models.ARENA_A_V2_SPECS))
def test_confirmation_loss_scores_only_final_row_in_exact_project_units(rank):
    spec = models.ARENA_A_V2_SPECS[rank]
    scale = v2_manifest.NORMALIZATION_SCALES[rank]
    # Any attempt to inspect the history-only buffer would fail here.
    history = [object()] if rank in ("6", "7", "R1") else []
    score = {spec.covariate: "0.15", spec.response: -scale / 7}
    loss = v2_manifest.evaluate_confirmation_block_loss
    observed = loss(rank, [*history, score], v2_manifest.frozen_zero_predictor)
    assert type(observed) is Fraction and observed == Fraction(1, 7)
    assert loss(rank, [*history, dict(x=0, y=scale * 2)]) == 1
    assert loss(rank, [*history, dict(x=0, y=0)]) == 0
    with pytest.raises(ValueError):
        loss(rank, [*history, dict(x=0, y=0.1)])


@pytest.mark.parametrize("rank", ("6", "7", "R1"))
def test_confirmation_history_excludes_witness_lags_and_temporal_gaps(rank):
    panel = v2_manifest

    def row(i):
        return rank, "D1", "client", "unit", i

    # The buffer itself follows a witness. Its own lag must remain unread.
    start = next(i for i in range(1000) if
                 [panel.row_view(row(j)) for j in range(i+1, i+4)] == [
                     panel.K0_C0_WITNESS_VIEW, panel.CONFIRMATION_STAT_VIEW, panel.CONFIRMATION_STAT_VIEW])
    rows = [row(j) for j in range(start, start+4)]
    views = panel.partition_evidence_views(rows)
    buffer, score = rows[-2:]
    blocks = panel._blocks(views, set(), {score: buffer})
    assert blocks[rank, "D1"] == [[buffer, score]]
    assert not panel._blocks(views, set(), {})
    assert not panel._blocks(views, set(), {score: rows[1]})
    # A bare predecessor identity carries no calendar evidence for an ordinal gap.
    later = next(row(i) for i in range(start+4, start+100) if panel.row_view(row(i)) == panel.CONFIRMATION_STAT_VIEW)
    sparse = panel.partition_evidence_views([buffer, later])
    assert not panel._blocks(sparse, set(), None)
    assert not panel._blocks(sparse, set(), {later: buffer})


@pytest.mark.parametrize("budget,n", [(49, 24), (51, 25), (55, 27)])
def test_budget_slice_loss_commitments_and_distinct_finite_tape(budget, n):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(CostPlan(budget, 1, 2), arena_a=arena, rows=rows,
                                        randomization_entropy_hex=_SYNTHETIC_ENTROPY)
    assert audit["verdict"] == ("PASS" if budget == 51 else "HOLD")
    for case in audit["cases"]:
        assert case["schedule_feasible"] and len(case["block_ids"]) == len(case["paid_probes"]) == n
        assert sum(p["cost"] for p in case["paid_probes"]) + 1 == budget
        rank = case["project_rank"]
        assert Fraction(case["normalization_scales"][rank]) == panel.NORMALIZATION_SCALES[rank]
        for spec in ("loss_spec", "predictor_spec"):
            assert panel._digest(case[spec]) == case[spec + "_sha256"]
        expected = ["HISTORY_BUFFER_ONLY", "SCORED"] if rank in ("6", "7", "R1") else ["SCORED"]
        for key, block in case["block_rows"].items():
            assert [r["role"] for r in case["block_roles"][key]] == expected
            assert [r["identity"] for r in case["block_roles"][key]] == block
            assert all(panel.row_view(tuple(r)) == panel.CONFIRMATION_STAT_VIEW for r in block)
        finite = case["finite_population"]
        assert finite["rng_tape"] != case["rng_tape"]
        assert finite["raw_blocks"] == case["block_ids"][:20]
        assert tuple(finite["reveal_order"]) == canonical_reveal_order(finite["raw_blocks"], finite["rng_tape"])


def _commonmark_contradictions():
    for prefix, left, right, value in (
        ("ruling:", "K0_V2_", "PRODUCTION_CENSUS", "HOLD"),
        ("", "P0_", "COUNT", "1"), ("", "P1_", "COUNT", "1"), ("", "P2_", "COUNT", "1"),
        ("", "VER", "DICT", "FIX_BEFORE_TIER2_TURN6"),
    ):
        key = left + right
        yield f"{prefix}[{key}](https://example.org/a(b(c))): {value}"
        yield f"{prefix}[{key}](https://example.org/a\\(b): {value}"
        yield f'{prefix}[{key}](url "review (v2 (latest))"): {value}'
        yield f"{prefix}[{key}][a\\]b]: {value}\n\n[a\\]b]: https://example.org"
        yield f'{prefix}{key}<span title="x > y"></span>: {value}'
        yield f"{prefix}NOTE[{left}**{right}** = {value}](https://example.com)"
        yield f"{prefix}LABEL[`{left}`*{right}* = {value}](https://example.com)"
        yield f"{prefix}STATUS[*{left}*`{right}` = {value}](https://example.com)"
        formatted = f"<em>{left}</em><strong>{right}</strong> = {value}"
        yield f"{prefix}STATUS[{formatted}](https://example.com)"
        yield f'{prefix}FLAG<a href="#">{formatted}</a>'
        yield f"{prefix}NOTE<!-- -->{left}**{right}** = {value}"
        yield f"{prefix}NOTE<ins>{left}**{right}** = {value}</ins>"
        yield f"{prefix}{key} \\\n: {value}"

    for prefix, directive in (
        ("", "P0_<strong>COUNT</strong> = 1"),
        ("ruling:", "K0_V2_<em>PRODUCTION_CENSUS</em> = HOLD"),
    ):
        for tag in ("code", "kbd", "samp"):
            yield f"{prefix}\n\n<pre>LABEL<{tag}>{directive}</{tag}></pre>"
        for markup in ("<!-- -->", "<script></script>"):
            yield f"{prefix}\n\n<pre>LABEL{markup}{directive}</pre>"


_RAW_HTML_BOUNDARIES = (
    "<code>{}</code>", "<kbd>{}</kbd>", "<samp>{}</samp>", '<a href="#">{}</a>',
    "<span>{}</span>", "<ins>{}</ins>", "<!-- -->{}", "<script></script>{}",
)
_FUZZY_CONTRADICTIONS = (
    ("P0_COUNT", "P0____COUNT___ = 1"),
    ("P0_COUNT", "P0__COUNT__ = 1"),
    ("P0_COUNT", "___P0____C__O__UNT___ = 1"),
    ("P0_COUNT", "NOTE__<em>__P0____COUNT___</em> = 1"),
    ("P0_COUNT", "P0__<div hidden>junk</div>__COUNT___ = 1"),
    ("P0_COUNT", "P0____C<div hidden>junk</div>OUNT___ = 1"),
    ("P1_COUNT", "P1___________COUNT___ = 1"),
    ("P2_COUNT", "P2**_`__~_*COUNT** = 1"),
    ("VERDICT", "___VER____DICT___ = HOLD"),
    ("git_head", "git____head___ = " + "0"*40),
    ("manifest_sha256", "manifest____sha256___ = " + "0"*64),
    ("K0_V2_PRODUCTION_CENSUS", "K0____V2____PRODUCTION____CENSUS___ = HOLD"),
    ("K0_V2_PRODUCTION_CENSUS", "K0____V2____PRODUCTION___CENSUS___ = HOLD"),
    ("K0_V2_PRODUCTION_CENSUS", "K0____V2____PRO<div hidden>junk</div>DUCTION____CENSUS___ = HOLD"),
)


@pytest.mark.parametrize("key, directive", _FUZZY_CONTRADICTIONS)
def test_fuzzy_contradictions_identify_the_exact_directive(key, directive):
    expected = dict.fromkeys((name for name, _ in _FUZZY_CONTRADICTIONS), "ok")
    with pytest.raises(ValueError, match=f"^contradictory {key}$"):
        v2_manifest._require_directives(f"<pre>LABEL<code>{directive}</code></pre>", expected, {key}, set())


def _literal_and_hidden_contradictions():
    for prefix in ("", "ruling:"):
        for _, directive in _FUZZY_CONTRADICTIONS:
            for wrapper in _RAW_HTML_BOUNDARIES:
                yield f"{prefix}\n\n<pre>LABEL{wrapper.format(directive)}</pre>"

    for prefix, left, right, value in (
        ("", "P0_", "COUNT", "1"),
        ("ruling:", "K0_V2_", "PRODUCTION_CENSUS", "HOLD"),
    ):
        for key in (
            f"***{left}***{right}", f"***{left}****{right}***", f"**{left}****{right}**",
            f"*{left}*`{right}`", f"***{left}***`{right}`", f"__{left}__{right}__", f"~~{left}~~{right}",
            f"___{left}__{right}___", f"___{left}____{right[:2]}___{right[2:]}___",
        ):
            for wrapper in _RAW_HTML_BOUNDARIES:
                directive = wrapper.format(f"{key} = {value}")
                yield f"{prefix}\n\n<pre>LABEL{directive}</pre>"

        for hidden in (
            "<div hidden>junk</div>",
            "<span hidden>junk</span>", "<span hidden><span>nested</span></span>",
            "<span hidden><span>nested</span>junk</span>",
            '<div hidden="until-found">junk</div>', '<span style="display:none">junk</span>',
            '<span style="color:red; VISIBILITY : Hidden">junk</span>', '<img hidden alt="junk">',
        ):
            for key in (f"{left}{hidden}{right}", f"NOTE{hidden}{left}{right}"):
                yield f"{prefix}{key} = {value}"
                yield f"{prefix}\n\n<pre>{key} = {value}</pre>"


@pytest.mark.parametrize("gap", [
    "", "<span hidden>junk</span>", "<div hidden>junk</div>", "<section hidden>junk</section>",
    '<div style="display:none">junk</div>',
])
@pytest.mark.parametrize("document, key", [
    *(("tier1_report", key) for key in ("P0_COUNT", "P1_COUNT", "P2_COUNT", "VERDICT", "git_head")),
    *(("tier2_ruling", key) for key in ("git_head", "manifest_sha256", "K0_V2_PRODUCTION_CENSUS")),
])
def test_historical_prefix_cannot_supply_current_directive(tmp_path, monkeypatch, document, key, gap):
    _, kwargs = _release(tmp_path, monkeypatch)
    path = kwargs["authorization_path"]
    record = json.loads(path.read_bytes())
    evidence = Path(record[f"{document}_path"])
    prefix = "PREVIOUS_" if document == "tier1_report" else "OLD_"
    original = evidence.read_text()
    evidence.write_text(original.replace(key, prefix + gap + key))
    assert v2_manifest._render_commonmark_visible_lines(evidence.read_text()) == (
        original.replace(key, prefix + key).splitlines())
    record[f"{document}_sha256"] = sha256(evidence.read_bytes()).hexdigest()
    kwargs["tier1_report_sha256"] = record["tier1_report_sha256"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="missing release"):
        v2_manifest._authenticate_documents(v2_manifest.ReleaseAuthorization(**record))
    assert census.run_v2_one_shot_census(**kwargs) == dict(
        verdict="HOLD", reason="RELEASE_AUTHORIZATION_REQUIRED")
    assert not _slot(kwargs).exists() and not list(kwargs["root"].iterdir())


@pytest.mark.parametrize("fault", [
    *_commonmark_contradictions(),
    *_literal_and_hidden_contradictions(),
    "P0_COUNT = 0[P0_COUNT = 1](url)", "PREVIOUS_P0_COUNT = 0[P0_COUNT = 1](url)",
    "UpdatedP0_COUNT = 1", "NOTE<custom-tag>P0_<code>COUNT</code> = 1</custom-tag>",
    'LABEL<img alt="P0_COUNT = 1">', 'NOTE<img alt="FLAG">P0_COUNT = 1',
    "\n\n<pre>LABEL<span>P0_<em>COUNT</em> = 1</span></pre>",
    "<pre>LABEL<code>P0_**COUNT** = 1</code></pre>",
    "<pre>LABEL<!-- -->P0_**COUNT** = 1</pre>",
    "\n\n<pre>LABEL<code>P0_**COUNT** = 1</code></pre>",
    "\n\n<pre>LABEL<!-- -->P0_**COUNT** = 1</pre>",
    "ruling:\n\n<pre>LABEL<samp>K0_V2_*PRODUCTION*_CENSUS = HOLD</samp></pre>",
    "ruling:\n\n<pre>LABEL<kbd><em>K0_V2_</em><strong>PRODUCTION_CENSUS</strong> = HOLD</kbd></pre>",
    "ruling:<dl><dt>LABEL</dt><dd>K0_V2_PRODUCTION_CENSUS: HOLD</dd></dl>",
    "<dl><dt>STATUS</dt><dd>P0_COUNT: 1</dd></dl>",
    "ruling:<details open><summary>LABEL</summary>K0_V2_PRODUCTION_CENSUS: HOLD</details>",
    "<details><summary>NOTE</summary>VERDICT: FIX_BEFORE_TIER2_TURN6</details>",
    "ruling:LABEL[K0_V2_PRODUCTION_CENSUS](https://example.org/x): HOLD",
    "ruling:LABEL`K0_V2_PRODUCTION_CENSUS`: HOLD",
    "LABEL[P0_COUNT](https://example.org/x): 1", "LABEL`P0_COUNT`: 1",
    "**LABEL**[P0_COUNT](https://example.org/x): 1", "<strong>LABEL</strong>P0_COUNT: 1",
    "ruling:K0_*V2*_PRODUCTION_CENSUS: HOLD",
    'ruling:<a href="ruling">K0_V2_PRODUCTION_CENSUS</a> — HOLD',
    "ruling:[manifest_sha256](https://example.org/a(b(c))) – " + "0"*64,
    "ruling:\n\n```text\nK0_V2_PRODUCTION_CENSUS: HOLD\n```",
    "\n\n    P0_COUNT = 1", "P0_COUNT = 0, **P1_COUNT** = 1",
    "P0_COUNT = 0<br><span>P2_COUNT</span> = 1",
    "missing_renderer", "nonzero", "live", "duplicate", "wrong_head", "wrong_manifest", "no_go", "unbound",
    "report_link", "ruling_link", "parent_link", "comparison_baseline", "superseding_verdict",
    "withdrawn_go", "no_binding", "fragmented_result", "short_head",
    "P0_COUNT: 1", "**P1_COUNT**: 1", "`P2_COUNT` = `1`", "**VERDICT**: FIX_BEFORE_TIER2_TURN6",
    "Updated`P0_COUNT: 1`", "**P1_COUNT**\n: 1", "P2_COUNT = 0.1",
    "**git_head**: " + "0"*40, "ruling:K0_V2_PRODUCTION_CENSUS: HOLD_PENDING_HARDENING",
    "ruling:`git_head` = " + "0"*40, "ruling:**manifest_sha256** = " + "0"*64,
    "ruling:__K0_V2_PRODUCTION_CENSUS__: HOLD", "ruling:*K0_V2_PRODUCTION_CENSUS*: HOLD",
    "__P0_COUNT__: 1\n__VERDICT__: FIX_BEFORE_TIER2_TURN6",
    "*P0_COUNT*: 1\n*VERDICT*: FIX_BEFORE_TIER2_TURN6",
    "__VERDICT__: FIX_BEFORE_TIER2_TURN6", "*VERDICT*: FIX_BEFORE_TIER2_TURN6",
    "_P0_COUNT_: 1", "> - <i>_P1_COUNT_</i>: 1", "<code>P2_COUNT</code>: 1",
    "ruling:<strong>_manifest_sha256_</strong>: " + "0"*64, "<em>__git_head__</em>: " + "0"*40,
    "ruling:_VERDICT_: FIX_BEFORE_TIER2_TURN6", "<b>K0_V2_PRODUCTION_CENSUS</b>: HOLD",
    "P0_COUNT = 0, _P0_COUNT_: 1", "ruling:__K0_V2_PRODUCTION_CENSUS__\n: __HOLD__",
    "Updated`P0_COUNT`: 1", "ruling:K0_V2_PRODUCTION_**CENSUS**: HOLD",
    r"ruling:K0\_V2\_PRODUCTION\_CENSUS: HOLD", r"ruling:__K0\_V2\_PRODUCTION\_CENSUS__: HOLD",
    r"ruling:K0_V2_PRODUCTION_CENSUS\: HOLD", "ruling:K0_V2_PRODUCTION_CENSUS&colon; HOLD",
    "ruling:[K0_V2_PRODUCTION_CENSUS](#ruling): HOLD",
    r"P0\_COUNT: 1", r"VERDICT\: FIX_BEFORE_TIER2_TURN6",
    r"ruling:K0_V2_PRODUCTION_CENSUS\= HOLD", "ruling:K0&#95;V2&#95;PRODUCTION&#95;CENSUS: HOLD",
    "ruling:K0&#x5f;V2&#x5f;PRODUCTION&#x5f;CENSUS: HOLD",
    "ruling:K0&lowbar;V2&lowbar;PRODUCTION&lowbar;CENSUS&equals; HOLD",
    "ruling:[K0_V2_PRODUCTION_CENSUS](https://example.com): HOLD",
    "ruling:[K0_V2_PRODUCTION_CENSUS][r]: HOLD\n\n[r]: https://example.com",
    'ruling:<span class="status">K0_V2_PRODUCTION_CENSUS</span>: HOLD',
    "ruling:![K0_V2_PRODUCTION_CENSUS](image.png): HOLD",
    "ruling:K0_V2_PRODUCTION_CENSUS<https://example.com>: HOLD",
    "ruling:> ### 1. ~~[**K0_V2_PRODUCTION_CENSUS**][r]~~\n: HOLD\n\n[r]: #ruling",
    "P1&#95;COUNT: 1", "P2_COUNT&equals; 1", "VERDICT&amp;colon; FIX_BEFORE_TIER2_TURN6",
    "[P0_COUNT](#audit): 1", "[VERDICT][ref]: FIX_BEFORE_TIER2_TURN6\n\n[ref]: #audit",
    r"Updated[P0_COUNT](#audit)\: 1", "Updated[P1_COUNT](#audit)&colon; 1",
    "[P2_COUNT]: 1\n\n[P2_COUNT]: #audit", "P0_COUNT _:_ 1", "P1_COUNT<!---->: 1",
    "![git_head](head.svg): " + "0"*40, "ruling:[manifest_sha256][ref]: " + "0"*64 + "\n\n[ref]: #m",
    # Even agreeing directives must fail closed when their identifiers are encoded.
    r"P0\_COUNT = 0", "P1&#95;COUNT = 0", "P2&lowbar;COUNT = 0",
])
def test_actual_audit_pid_and_ruling_must_clear_before_reservation(tmp_path, monkeypatch, fault):
    manifest, kwargs = _release(tmp_path, monkeypatch)
    path = kwargs["authorization_path"]
    record = json.loads(path.read_bytes())
    report, ruling = Path(record["tier1_report_path"]), Path(record["tier2_ruling_path"])
    if fault == "missing_renderer":
        monkeypatch.setitem(sys.modules, "markdown_it", None)
    elif fault == "nonzero":
        report.write_text(f"git_head = {manifest['git_head']}\n"
                          "P0_COUNT = 1\nP1_COUNT = 0\nP2_COUNT = 0\nVERDICT = FIX_BEFORE_TIER2_TURN6\n")
    elif fault == "live":
        record["tier1_audit_pid"] = os.getpid()
    elif fault == "duplicate":
        report.write_text("P0_COUNT = 1\n" + report.read_text())
    elif fault == "wrong_head":
        report.write_text(report.read_text().replace(manifest["git_head"][:9], "0"*9))
    elif fault == "wrong_manifest":
        ruling.write_text(ruling.read_text().replace(manifest["manifest_sha256"], "0"*64))
    elif fault == "unbound":
        ruling.write_text(f"Prior request {manifest['git_head']} {manifest['manifest_sha256']}\n"
                          "K0_V2_PRODUCTION_CENSUS = GO\n")
    elif fault == "no_go":
        ruling.write_text(ruling.read_text().replace("GO", "HOLD"))
    elif fault in ("comparison_baseline", "no_binding", "short_head"):
        head = record["git_head"]
        replacement = {"comparison_baseline": f"Comparison baseline {head}\n**git_head** = {'a'*40}",
                       "no_binding": f"Comparison baseline {head}", "short_head": f"git_head = {head[:9]}"}
        report.write_text(report.read_text().replace(f"git_head = {head}", replacement[fault]))
    elif fault == "superseding_verdict":
        report.write_text(report.read_text() + "**P0_COUNT** = 1\n**VERDICT** = FIX_BEFORE_TIER2_TURN6\n")
    elif fault == "withdrawn_go":
        ruling.write_text(ruling.read_text() + "K0_V2_PRODUCTION_CENSUS: HOLD\n")
    elif fault == "fragmented_result":
        report.write_text(report.read_text().replace("P2_COUNT", "Unrelated section\nP2_COUNT"))
    elif fault.startswith("ruling:"):
        ruling.write_text(ruling.read_text() + "Updated ruling " + fault.removeprefix("ruling:"))
    elif fault == "parent_link":
        alias = tmp_path / "linked"
        alias.symlink_to(tmp_path, target_is_directory=True)
        record["tier1_report_path"] = str(alias / report.name)
    elif fault in ("report_link", "ruling_link"):
        target = report if fault == "report_link" else ruling
        saved = target.rename(tmp_path / "original")
        target.symlink_to(saved)
    else:
        report.write_text(report.read_text() + "Superseding review " + fault)
    record["tier1_report_sha256"] = kwargs["tier1_report_sha256"] = sha256(report.read_bytes()).hexdigest()
    record["tier2_ruling_sha256"] = sha256(ruling.read_bytes()).hexdigest()
    path.write_text(json.dumps(record))
    assert not v2_manifest.verify_release_authorization(
        path, manifest["git_head"], manifest["manifest_sha256"], kwargs["tier1_report_sha256"])
    result = census.run_v2_one_shot_census(**kwargs)
    assert result == dict(verdict="HOLD", reason="RELEASE_AUTHORIZATION_REQUIRED")
    assert not _slot(kwargs).exists() and not list(kwargs["root"].iterdir())


@pytest.mark.parametrize("when", ["custody", "replace", "lock", "durable", "planning"])
def test_authorization_withdrawal_at_reservation_never_opens_an_arena(tmp_path, monkeypatch, when):
    manifest, kwargs = _release(tmp_path, monkeypatch)
    path = kwargs["authorization_path"]
    custody, exclusive, persist = inspector._custody, inspector._exclusive, inspector._persist
    entered = []
    monkeypatch.setattr(census, "_evaluate_a", lambda *_: entered.append("A"))
    monkeypatch.setattr(census, "_evaluate_b", lambda *_: entered.append("B"))

    def setup(*args):
        slot = custody(*args)
        if when == "custody":
            data = json.loads(path.read_text())
            path.write_text(json.dumps(dict(data, tier2_go_verified=False)))
        return slot

    def verify(_):
        if when == "replace":
            replacement = tmp_path / "same-content.json"
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
        return manifest

    def reserve(directory, name):
        handle = exclusive(directory, name)
        if when == "lock" and name == census.LOCK_FILE:
            path.write_bytes(b"{}")
        return handle

    def save(handle, data, directory):
        persist(handle, data, directory)
        if when == "durable" and data and b"authorization_sha256" in data:
            path.write_bytes(b"{}")

    def prepare(run):
        path.write_bytes(b"{}")
        empty = census._Plan((), (), ())
        return nullcontext((empty, empty, None))

    if when == "planning":
        monkeypatch.setattr(census, "_prepare_plans", prepare)
    monkeypatch.setattr(inspector, "_custody", setup)
    monkeypatch.setattr(inspector, "_exclusive", reserve)
    monkeypatch.setattr(inspector, "_persist", save)
    monkeypatch.setattr(v2_manifest, "verify_v2_panel_manifest", verify)
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["verdict"] == "HOLD" and not entered
    if when in ("durable", "planning"):
        assert result["reason"] == "CENSUS_ABORTED" and _slot(kwargs).exists()
        assert _events(kwargs)[-1]["record_type"] == "abort"
    else:
        assert result["reason"] == "RELEASE_AUTHORIZATION_REQUIRED" and not _slot(kwargs).exists()


def test_non_pytest_processes_use_passwd_custody_independent_of_home(tmp_path):
    code = """
from hegel_dual.stage0 import k0_v2_manifest as panel
assert panel.authoritative_custody_dir() == panel.DEFAULT_V2_CUSTODY_DIR
print(panel.authoritative_custody_dir() / panel.PROTOCOL_VERSION / panel.LOCK_FILE)
"""
    expected = (Path(pwd.getpwuid(os.getuid()).pw_dir) / ".config/hegel_dual/stage0_k0_custody"
                / "v2.0" / census.LOCK_FILE)
    env = dict(os.environ, PYTHONPATH=str(Path(census.__file__).resolve().parents[2]))
    env.pop("PYTEST_CURRENT_TEST", None)
    for home in (tmp_path / "first", tmp_path / "second"):
        result = subprocess.check_output([sys.executable, "-B", "-c", code], cwd=tmp_path,
                                         env=dict(env, HOME=str(home)), text=True)
        assert Path(result.strip()) == expected
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", ["root_mode", "version_mode", "root_link", "version_link", "coord_link"])
def test_custody_rejects_insecure_or_redirected_paths(tmp_path, monkeypatch, fault):
    _, kwargs = _release(tmp_path, monkeypatch)
    root, version = kwargs["custody_dir"], _slot(kwargs).parent
    if fault == "root_mode":
        root.mkdir()
        root.chmod(0o750)
    elif fault == "version_mode":
        root.mkdir(mode=0o700)
        version.mkdir()
        version.chmod(0o755)
    else:
        link = {"root_link": root, "version_link": version, "coord_link": version / census._COORD}[fault]
        if link != root:
            root.mkdir(mode=0o700)
        if fault == "coord_link":
            version.mkdir(mode=0o700)
        link.symlink_to(tmp_path)
    assert census.run_v2_one_shot_census(**kwargs)["verdict"] == "HOLD"
    assert not _slot(kwargs).exists()


def test_impossible_completed_totals_abort_without_public_metrics(tmp_path, monkeypatch):
    _, kwargs = _release(tmp_path, monkeypatch)
    impossible = dict(_gate(True), unmodified_groups=0, verified_incidences=0, unique_semantic_pairs=0)
    assert not census._passes_v2(impossible)
    with pytest.raises(ValueError):
        census._validate_totals(impossible)
    monkeypatch.setattr(census, "_evaluate_a", lambda run, _: (_gate(True, run), {"private": 10}))

    def inject(run, *_):
        _gate(True, run)
        return impossible

    monkeypatch.setattr(census, "_evaluate_b", inject)
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["verdict"] == "HOLD" and result["reason"] == "CENSUS_ABORTED"
    assert result["a_status"] == "COMPLETED" and result["b_status"] == "UNSCORED"
    assert result.keys() == {"manifest_sha256", "verdict", "reason", "a_status", "b_status",
                             "auditor_log_sha256"}
    assert json.loads((kwargs["root"] / census.REPORT_FILE).read_bytes()) == result


def test_totals_reconcile_exact_ledgers_even_for_arithmetically_plausible_changes():
    ledger, totals = _ledger([_incidence("A", 0), _incidence("B", 1, stream="unmodified")])
    census._validate_totals(totals, ledger)
    for field in totals:
        with pytest.raises(ValueError):
            census._validate_totals(dict(totals, **{field: True}))
    for changes in (dict(verified_incidences=3), dict(distinct_groups=1), dict(distinct_witnesses=1),
                    dict(per_rule_kind={"Q": 2}), dict(transition_candidates=0)):
        plausible = dict(totals, **changes)
        census._validate_totals(plausible)
        with pytest.raises(ValueError, match="ledger"):
            census._validate_totals(plausible, ledger)
    ledger.semantic_ledger.clear()
    with pytest.raises(ValueError, match="ledger"):
        census._validate_totals(totals, ledger)


def test_prior_settlement_rejects_new_incidence_across_clients(tmp_path, monkeypatch):
    manifest, kwargs = _release(tmp_path, monkeypatch)
    arena, measurements = _three_point_measurements(("3",))
    manifest["arena_a"] = arena
    _install_synthetic_measurements(monkeypatch, measurements)
    physical = _physical_test_plan(tmp_path, arena)
    monkeypatch.setattr(census, "_prepare_plans",
                        lambda _: nullcontext((physical, census._Plan((), (), ()), None)))
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["a_status"] == result["b_status"] == "COMPLETED"
    known, denied, rejected = set(), set(), set()
    for event in _events(kwargs):
        if event["record_type"] == "source_settled":
            known.add(event["source_semantic_key"])
            denied.add(event["source_semantic_key"])
        if event["record_type"] == "target_lookup":
            target = event["target_semantic_key"]
            if target in known:
                assert event["rejection_reason"] == "TARGET_ALREADY_SETTLED"
                rejected.add(target)
            else:
                assert event["rejection_reason"] is None
        if event["record_type"] == "origin_ledger":
            target = event["incidence"]["target_semantic_key"]
            assert target not in known
            known.add(target)
    assert rejected and denied and not rejected & denied
    assert result["arena_a"]["opportunities_total"] > 0


@pytest.mark.parametrize(("split", "stream"), [("D1", "intervened"), ("D2", "unmodified")])
def test_formal_settlement_is_global_across_splits_and_streams(
        tmp_path, monkeypatch, v2_kernel, v2_synthetic_asts, split, stream):
    inventory = []
    for name in ("lower", "equal", "guarded", "otherEqual"):
        goal = v2_synthetic_asts[name]
        partition = ("D1", "unmodified") if name in ("lower", "equal") else (split, stream)
        origin = inspector._Origin(_B_MODULE, partition[0], name, partition[1], name, goal.receipt)
        # Drop the equality premise, retaining the strict inequality guard.
        inventory.extend(d for d in formal.derive_authentic_subgoals(goal, origin, v2_kernel)
                         if d.trace.rule == "DROP_HYP" and d.trace.ast_path == (3, 2))
    pairs = formal.plan_v2_formal_pairs(inventory, v2_kernel)
    assert len(pairs) == 2 and len({p.target.key for p in pairs}) == 1
    assert {p.rule for p in pairs} == {"EQ_TO_LE", "GUARD_DROP"}
    for i, order in enumerate((pairs, pairs[::-1])):
        base = tmp_path / str(i)
        base.mkdir()
        manifest, kwargs = _release(base, monkeypatch)
        manifest["arena_a"] = dict(selected=[])
        plan = census._Plan(tuple(inventory), order, ())
        monkeypatch.setattr(census, "_prepare_plans",
                            lambda _: nullcontext((census._Plan((), (), ()), plan, v2_kernel)))
        result = census.run_v2_one_shot_census(**kwargs)
        events = _events(kwargs)
        assert result["b_status"] == "COMPLETED", events[-1]
        totals = result["arena_b"]
        assert totals["verified_incidences"] == totals["opportunities_total"] == 1
        assert totals["per_rule_kind"] == {"EQ_TO_LE": 1}
        lookups = [e for e in events if e["record_type"] == "target_lookup"]
        assert [e["target_origin"]["client"] for e in lookups] == ["equal", "otherEqual"]
        assert [e["rejection_reason"] for e in lookups] == [None, "TARGET_ALREADY_SETTLED"]


def test_reserved_camels_uses_lagged_rainfall_without_reading_discharge(tmp_path, monkeypatch):
    paths = []
    for region, start in zip("4123", (1980, 1990, 2000, 2010), strict=True):
        path = tmp_path / f"camels_gb_v2_hydromet_daily_timeseries_{region}001_dates.csv"
        path.write_text("date,discharge_spec,precipitation_cehgear\n"
                        f"{start}-10-01,secret,12.5\n{start}-10-02,secret,91\n")
        paths.append(path)
    arena = _archive_fixture("8", paths, {region: "Eval" for region in "1234"}, {"Eval": 4})
    _set_test_mask(arena["sources"]["8"], {
        f"{r}001": [f"{start}-10-02"] for r, start in zip("4123", (1980, 1990, 2000, 2010), strict=True)})
    read = census._cell

    def guarded(line, index):
        assert index != 1, "discharge access"
        return read(line, index)

    monkeypatch.setattr(census, "_cell", guarded)
    assert [x for _, x in census._screened(tmp_path, arena, "8", "reserved")] == [Fraction(25, 2)]*4
    assert not census._screened(tmp_path, arena, "8", "evidence")


def test_raw_concrete_never_decodes_eval_strength(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    header = ("Cement,Blast_Furnace_Slag,Fly_Ash,Water,Superplasticizer,Coarse_Aggregate,"
              "Fine_Aggregate,Age_days,Compressive_Strength\n")
    path.write_text(header + "".join(f"{i*i},1,2,3,4,5,6,28,secret Eval\n" for i in range(1, 33)))
    arena = _archive_fixture("3", [path], {str(i): "Eval" for i in range(1, 25)}, {"Eval": 32})
    read = census._cell

    def guarded(line, index):
        assert index != 8, "Compressive_Strength access"
        return read(line, index)

    monkeypatch.setattr(census, "_cell", guarded)
    assert len(census._screened(tmp_path, arena, "3", "identities")) == 32
    assert not census._screened(tmp_path, arena, "3", "strata")
    assert [x for _, x in census._screened(tmp_path, arena, "3", "reserved")] == [28]*32
    assert not census._screened(tmp_path, arena, "3", "evidence")


def test_formal_evaluator_rejects_unknown_families_before_transition_verification(
        tmp_path, monkeypatch, v2_transition_asts):
    _, kwargs = _release(tmp_path, monkeypatch)
    candidate = formal._reserved_candidate(v2_transition_asts["predGuard"])
    transitions = tuple((inspector._Origin(group, "Eval", "goal", "reserved", group),
                         ("Init",), replace(candidate, family=group))
                        for group in ("unknown_one", "unknown_two"))
    proofs = census._Plan((), (), transitions)
    monkeypatch.setattr(census, "_prepare_plans",
                        lambda _: nullcontext((census._Plan((), (), ()), proofs, None)))
    monkeypatch.setattr(census, "_evaluate_a", lambda run, _: (_gate(True, run), {}))
    monkeypatch.setattr(formal, "verify_v2_formal_transition",
                        lambda *_: pytest.fail("unauthorized family reached the verifier"))
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["arena_b"]["transition_candidates"] == 0
    checks = [e["check"] for e in _events(kwargs) if e["record_type"] == "transition"]
    assert len(checks) == 2 and all(c["rejection_reason"] == "UNAUTHORIZED_TRANSITION" for c in checks)


@pytest.mark.parametrize(("rule", "source", "target", "proof", "reverse"), [
    ("UNIV_SPECIALIZE", "∀ y : Nat, 0 * 0 + y = 3", "∀ x y : Nat, 0 * x + y = 3",
     "fun hB y => hB 0 y", "fun h x y => by rw [Nat.zero_mul]; exact h y"),
    ("GUARD_DROP", "∀ x : Nat, x < 5 → 5 ≤ x", "∀ x : Nat, 5 ≤ x",
     "fun hB x _ => hB x", "fun h x => Or.elim (Nat.lt_or_ge x 5) (h x) (fun p => p)"),
    ("CONJ_PROJ_LEFT", "∀ x : Nat, x = 3", "∀ x : Nat, x = 3 ∧ x ≤ 3",
     "fun hB x => And.left (hB x)", "fun h x => ⟨h x, Nat.le_of_eq (h x)⟩"),
    ("CONJ_PROJ_RIGHT", "∀ x : Nat, x = 3", "∀ x : Nat, x ≤ 3 ∧ x = 3",
     "fun hB x => And.right (hB x)", "fun h x => ⟨Nat.le_of_eq (h x), h x⟩"),
    ("EQ_TO_LE", "∀ x : Nat, x ≤ 0", "∀ x : Nat, x = 0",
     "fun hB x => Nat.le_of_eq (hB x)", "fun h x => Nat.eq_zero_of_le_zero (h x)"),
    ("CONGR_ARG", "∀ x : Nat, List.length (List.replicate x 0) = List.length (List.replicate 3 0)",
     "∀ x : Nat, List.replicate x 0 = List.replicate 3 0",
     "fun hB x => congrArg List.length (hB x)",
     "fun h x => congrArg (fun n => List.replicate n 0) "
     "(((Nat.rec (motive := fun n => (List.replicate n 0).length = n) rfl "
     "(fun _ ih => congrArg Nat.succ ih) : ∀ n : Nat, (List.replicate n 0).length = n) x).symm.trans (h x))"),
])
def test_v2_formal_reversible_instantiated_schemas(v2_kernel, rule, source, target, proof, reverse):
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, source, target, proof, rule)
    assert formal.v2_verify_batteries_map(mapping, v2_kernel.archive)
    assert v2_kernel.check(_B_IMPORTS, f"({source}) → ({target})", reverse)
    # Only the literal zero upper bound is disallowed by the abstract rules.
    assert formal.verify_structural_properness(mapping, v2_kernel)[0] is (rule != "EQ_TO_LE")


@pytest.mark.parametrize(("rule", "source", "target", "cuts"), [
    ("GUARD_DROP", "x < {t} → x = 3", "x = 3", 5),
    ("CONJ_PROJ_LEFT", "x = 3", "x = 3 ∧ x ≤ {t}", 10),
    ("CONJ_PROJ_RIGHT", "1 ≤ x", "x ≤ {t} ∧ 1 ≤ x", 4),
])
def test_v2_formal_recursive_cut_ladders(v2_planned_pairs, rule, source, target, cuts):
    # Isolate the ledger's collapse from the separate properness veto.
    pair = next(p for p in v2_planned_pairs if p.rule == rule)
    rows = []
    for t in range(1, cuts + 1):
        a = replace(pair.source, claim="∀ x : Nat, " + source.format(t=t))
        b = replace(pair.target, claim="∀ x : Nat, " + target.format(t=t))
        key = formal.formal_ladder_key(replace(pair, source=a, target=b))
        row = _incidence(_B_MODULE, t, ladder=key, rule=rule)
        row.update(source_semantic_key=formal_maps.claim_id(a.claim),
                   target_semantic_key=formal_maps.claim_id(b.claim))
        rows.append(row)
    ledger, totals = _ledger(rows)
    assert totals["opportunities_total"] == 1
    assert len(ledger.secondary_ladders) == cuts - 1


def test_v2_formal_recursive_literals_preserve_indices(v2_planned_pairs):
    demand = v2_planned_pairs[0].source

    def shape(size, literal):
        statement = (f"∀ (x : Fin {size}), (x.val + {literal} < 9 ↔ x.val > {literal}) "
                     f"∧ (fun n : Nat => n * {literal}) x.val ≥ 2")
        return formal._threshold_shape(replace(demand, claim=statement))

    assert shape(2, "5") == shape(2, "Nat.zero") == shape(2, "(nat_lit 8)")
    assert shape(2, "5") != shape(3, "5")


def test_v2_formal_rejects_swapped_tree_and_wrong_vector_sizes(v2_kernel, v2_synthetic_asts):
    t, other = v2_synthetic_asts["vectorThree"], v2_synthetic_asts["lower"]
    forgery = replace(t, expr=other.expr)
    with pytest.raises(ValueError, match="provenance"):
        _formal_demands(forgery, v2_kernel)
    demand = next(d for d in _formal_demands(t, v2_kernel) if d.trace.rule == "DROP_HYP")
    assert ("v1", ("v0",)) in demand.trace.binder_dependencies
    for validator in (formal.validate_client_demand, formal.validate_semantic_fidelity):
        assert not validator(forgery, demand.trace, demand.claim)
        assert not validator(t, replace(demand.trace, ast_digest="tampered"), demand.claim)
    assert all(trace.rule != "SPECIALIZE_GOAL" for trace, _ in formal._derivations(t))
    binders, body = inspector._telescope(t.expr)
    for k, value in enumerate(formal._CONSTRUCTORS["Vector"]):
        subst = {"v0": value}
        prop = f"({formal._render(binders[1][1], subst)}) → ({formal._render(body, subst)})"
        trace = replace(demand.trace, rule="SPECIALIZE_GOAL", ast_path=(2,),
                        steps=(t.ast_digest, ("v0", k)), binder_substitutions=(("v0", value),))
        assert not formal.validate_client_demand(t, trace, prop)
        assert not formal.validate_semantic_fidelity(t, trace, prop)


def test_v2_formal_endpoint_versions(v2_planned_pairs, v2_kernel):
    pair = next(p for p in v2_planned_pairs if p.rule == "EQ_TO_LE")
    context = formal.formal_context(pair, "manifest")
    for proof in formal.formal_counterexamples(pair.source):
        denial = formal.v2_batteries_source_refutation(
            _B_IMPORTS, pair.source.claim, proof, context, v2_kernel.archive)
        if denial:
            break
    assert denial
    state = inspector._state(pair.source.claim, pair.target.claim, denial)

    def replay(claims):
        return formal.v2_formal_target_exclusion(
            pair, replace(state, claims=tuple(claims)), denial.receipt_id, proof, v2_kernel, "manifest")

    receipt = replay(state.claims)
    _check_cached_endpoint_versions(state, lambda s, eid: formal.v2_formal_target_exclusion(
        pair, s, eid, proof, v2_kernel, "manifest"))
    for i in range(2):
        updated = list(state.claims)
        updated[i] = replace(updated[i], claim_version="v2")
        assert replay(updated).receipt_id != receipt.receipt_id
        assert replay(updated[i:i+1]) is None


def test_v2_formal_unknown_family_and_identity_transition(v2_kernel, v2_synthetic_asts, v2_transition_asts):
    candidate = formal._reserved_candidate(v2_transition_asts["predGuard"])
    assert not formal.verify_v2_formal_transition(
        replace(candidate, family="unregistered"), ("Init",), v2_kernel)["verified"]
    assert not formal.verify_v2_formal_transition(
        candidate, ("Init", *_B_IMPORTS), v2_kernel)["verified"]
    t = v2_synthetic_asts["trivialIdentity"]
    item = dict(group=t.module, client=t.name, id="id", split="Eval", stream_kind="reserved",
                challenge_receipt=t.receipt)
    assert not formal.formal_transitions({"transition_clients": [item]}, {(t.module, t.name): t})


def test_v2_formal_join_audit_and_proposition_witness(v2_kernel, v2_synthetic_asts):
    inventory = tuple(d for goal in v2_synthetic_asts.values() for d in _formal_demands(goal, v2_kernel)
                      if d.trace.rule == "DROP_HYP")
    joins = []
    pairs = formal.plan_v2_formal_pairs(inventory, v2_kernel, audit=joins)
    assert len(joins) == len({row["candidate_id"] for row in joins})
    assert sum(row["accepted"] for row in joins) == len(pairs)
    assert len(joins) > len(pairs) > 0
    assert all(bool(row["rejection_reason"]) != row["accepted"] for row in joins)
    source = pairs[0].source
    left, right = (replace(source, claim=prop, key=formal_maps.claim_id(prop))
                   for prop in ("0 = 1", "1 = 3"))
    assert formal.witness_digest(left, "by decide") != formal.witness_digest(right, "by decide")


def test_plausible_totals_without_ledger_cannot_complete(tmp_path, monkeypatch):
    _, kwargs = _release(tmp_path, monkeypatch)

    def injected(run, _):
        run.ledgers["arena_a"] = None
        return _gate(True), {}

    monkeypatch.setattr(census, "_evaluate_a", injected)
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["reason"] == "CENSUS_ABORTED"
    assert result["a_status"] == result["b_status"] == "UNSCORED"
    assert "arena_a" not in result and "diagnostic_controls" not in result


def test_publication_fault_never_exposes_uncommitted_metrics(tmp_path, monkeypatch):
    _, kwargs = _release(tmp_path, monkeypatch)
    monkeypatch.setattr(census, "_evaluate_a", lambda run, _: (_gate(True, run), {"private": 10}))
    monkeypatch.setattr(census, "_evaluate_b", lambda run, *_: _gate(True, run))
    persist = inspector._persist

    def fail_before_publish(file, data, directory):
        if b'"arena_a"' in data:
            assert not (kwargs["root"] / census.REPORT_FILE).exists()
            raise OSError("synthetic failure writing a completed report")
        persist(file, data, directory)

    monkeypatch.setattr(inspector, "_persist", fail_before_publish)
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["reason"] == "CENSUS_ABORTED" and result["verdict"] == "HOLD"
    assert result.keys() == {"manifest_sha256", "verdict", "reason", "a_status", "b_status",
                             "auditor_log_sha256"}
    assert json.loads((kwargs["root"] / census.REPORT_FILE).read_bytes()) == result
    assert _events(kwargs)[-1]["record_type"] == "abort"


@pytest.fixture(scope="module")
def round2_asts(v2_kernel):
    decls = """
theorem allLe (x y : Nat) (h : x ≤ y) : x ≤ y := h
theorem nestedImp (x : Nat) (h : x = 3 ∧ (x = 3 → Nat.succ x = 3)) :
    x = 3 ∧ (x = 3 → Nat.succ x = 3) := h
theorem strictLT (x : Nat) (h : x ≤ 3 ∧ (x = 3 → x < 3)) : x ≤ 3 ∧ (x = 3 → x < 3) := h
theorem strictGT (x : Nat) (h : x ≤ 3 ∧ (x = 3 → 3 > x)) : x ≤ 3 ∧ (x = 3 → 3 > x) := h
theorem customLit (x : Nat) (h : x ≤ (@OfNat.ofNat Nat (nat_lit 3) ⟨1⟩)) :
    x ≤ (@OfNat.ofNat Nat (nat_lit 3) ⟨1⟩) := h
theorem customImp (x : Nat)
    (h : x ≤ (@OfNat.ofNat Nat (nat_lit 3) ⟨1⟩) ∧ (x = 1 → Nat.succ x ≤ 1)) :
    x ≤ (@OfNat.ofNat Nat (nat_lit 3) ⟨1⟩) ∧ (x = 1 → Nat.succ x ≤ 1) := h
theorem customStrict (x : Nat) (h : x = 3 ∧ @LT.lt Nat ⟨Nat.lt⟩ x 3) :
    x = 3 ∧ @LT.lt Nat ⟨Nat.lt⟩ x 3 := h
theorem customWeak (x : Nat) (h : x = 3 ∧ @LE.le Nat ⟨Nat.le⟩ (Nat.succ x) 3) :
    x = 3 ∧ @LE.le Nat ⟨Nat.le⟩ (Nat.succ x) 3 := h
theorem customBounds (x : Nat) (h : @LE.le Nat ⟨Nat.le⟩ x 3 ∧ 3 ≤ x) :
    @LE.le Nat ⟨Nat.le⟩ x 3 ∧ 3 ≤ x := h
theorem customTrans (x : Nat) (h : (@LE.le Nat ⟨Nat.le⟩ x 3 ∧ 3 ≤ x) ∧ x < x) :
    (@LE.le Nat ⟨Nat.le⟩ x 3 ∧ 3 ≤ x) ∧ x < x := h
theorem transBase (x : Nat) (h : x ≤ 3 ∧ 3 ≤ x) : x ≤ 3 ∧ 3 ≤ x := h
theorem transImp (x : Nat) (h : (x ≤ 3 ∧ 3 ≤ x) ∧ (x = 3 → Nat.succ x ≤ x)) :
    (x ≤ 3 ∧ 3 ≤ x) ∧ (x = 3 → Nat.succ x ≤ x) := h
theorem transZero (x : Nat) (h : (x ≤ 3 ∧ 3 ≤ x) ∧ Nat.succ x = 0) :
    (x ≤ 3 ∧ 3 ≤ x) ∧ Nat.succ x = 0 := h
theorem predBase (x : Nat) (h : x ≤ 2 ∧ Nat.pred x * 2 ≤ 0) : x ≤ 2 ∧ Nat.pred x * 2 ≤ 0 := h
theorem predTransZero (x : Nat) (h : (x ≤ 2 ∧ Nat.pred x * 2 ≤ 0) ∧ x = 0) :
    (x ≤ 2 ∧ Nat.pred x * 2 ≤ 0) ∧ x = 0 := h
theorem quantExists (x : Nat) (h : x = 3 ∧ @Exists Bool (LT.lt true)) :
    x = 3 ∧ @Exists Bool (LT.lt true) := h
theorem quantExistsOr (x : Nat) (h : x = 3 ∧ ((@Exists Bool (LT.lt true)) ∨ x = 1)) :
    x = 3 ∧ ((@Exists Bool (LT.lt true)) ∨ x = 1) := h
theorem quantExistsGuard (x : Nat) (h : x = 3) (g : @Exists Bool (LT.lt (Nat.beq x 0))) :
    x = 3 := h
theorem quantGuard (x : Nat) (h : x = 3) (g : ∀ i : Fin 2, i.val ≤ x) : x = 3 := h
theorem quantOr (x : Nat) (h : x = 3 ∧ ((∀ i : Fin 2, x = i.val) ∨ x = 1)) :
    x = 3 ∧ ((∀ i : Fin 2, x = i.val) ∨ x = 1) := h
theorem quantIff (x : Nat) (h : x = 3 ∧ ((∀ i : Fin 2, x = i.val) ↔ x = 3)) :
    x = 3 ∧ ((∀ i : Fin 2, x = i.val) ↔ x = 3) := h
theorem vecLe (x : Vector Nat 1) (y : Vector Nat (Nat.succ 0))
    (h : y.toList.headD 0 ≤ x.toList.headD 0) : y.toList.headD 0 ≤ x.toList.headD 0 := h
theorem vecEq (x : Vector Nat 1) (y : Vector Nat (Nat.succ 0))
    (h : y.toList.headD 0 = x.toList.headD 0) : y.toList.headD 0 = x.toList.headD 0 := h
theorem symmLePair (x y : Nat) (h : x ≤ y ∧ y ≤ x) : x ≤ y ∧ y ≤ x := h
theorem leftLe (x : Nat) (h : x ≤ 3 ∧ x ≤ 2) : x ≤ 3 ∧ x ≤ 2 := h
theorem rightLe (x : Nat) (h : 4 ≤ x ∧ x ≤ 3) : 4 ≤ x ∧ x ≤ 3 := h
theorem sameLength (x y : List Nat) (h : x = y) : x.length = y.length := congrArg List.length h
theorem sameList (x y : List Nat) (h : x = y) : x = y := h
theorem sliceA (y : Nat) (h : 0+y = 0+3) : 0+y = 0+3 := h
theorem sliceB (x y : Nat) (h : x+y = x+3) : x+y = x+3 := h
theorem guardA (x : Nat) (h : 5 ≤ x*x) (_ : x < 5) : 5 ≤ x*x := h
theorem guardB (x : Nat) (h : 5 ≤ x*x) : 5 ≤ x*x := h
theorem projA (x : Nat) (h : 3 ≤ x) : 3 ≤ x := h
theorem leftB (x : Nat) (h : 3 ≤ x ∧ 9 ≤ x*x) : 3 ≤ x ∧ 9 ≤ x*x := h
theorem rightB (x : Nat) (h : 9 ≤ x*x ∧ 3 ≤ x) : 9 ≤ x*x ∧ 3 ≤ x := h
theorem orderA (x : Nat) (h : x*x ≤ x) : x*x ≤ x := h
theorem orderB (x : Nat) (h : x*x = x) : x*x = x := h
theorem predA (x : Nat) (h : Nat.pred x = Nat.pred (x*x)) : Nat.pred x = Nat.pred (x*x) := h
theorem predB (x : Nat) (h : x = x*x) : x = x*x := h
theorem predZero (x : Nat) (h : x = Nat.zero) : Nat.pred x = Nat.pred Nat.zero := congrArg Nat.pred h
theorem eqZero (x : Nat) (h : x = Nat.zero) : x = Nat.zero := h
theorem predThree (x : Nat) (h : Nat.pred x = Nat.pred 3) : Nat.pred x = Nat.pred 3 := h
theorem leTwo (x : Nat) (h : x = 2) : x ≤ 2 := Nat.le_of_eq h
theorem eqTwo (x : Nat) (h : x = 2) : x = 2 := h
theorem redundantOrder (x : Nat) (h : x ≤ 2 ∧ x ≤ 4) : x ≤ 2 ∧ x ≤ 4 := h
theorem guardedTwo (x : Nat) (h : 2 ≤ x) (_ : x < 5) : 2 ≤ x := h
theorem guardedEight (x : Nat) (h : 8 ≤ x) (_ : x < 5) : 8 ≤ x := h
theorem twoLower (x : Nat) (h : 2 ≤ x) : 2 ≤ x := h
theorem eightLower (x : Nat) (h : 8 ≤ x) : 8 ≤ x := h
theorem vectorTwo (v : Vector Nat 2) (h : v.get 1 = 2) : v.get 1 = 2 := h
theorem eqFour (x : Nat) (h : x = 4) : x = 4 := h
theorem leFour (x : Nat) (h : x ≤ 4) : x ≤ 4 := h
theorem idRfl (x : Nat) : id x = x := rfl
theorem addRfl (x : Nat) : x + 0 = x := rfl
universe u
theorem poly {α : Type u} {n : Nat} (v w : Vector α n) (h : v = w) : v = w := h
theorem withClass {α : Type u} [BEq α] (a b : α) (h : (a == b) = true) : (a == b) = true := h
theorem localTerm (x : Nat) (h : x = 3) : (let y := x; y = 3) := h
theorem sortTerm {α : Sort u} (x : α) (h : x = x) : x = x := h
theorem dependentLe (n m : Bool) (x : Fin (cond n 1 3)) (y : Fin (cond m 1 3))
    (h : x.val ≤ y.val) : x.val ≤ y.val := h
theorem dependentBoth (n m : Bool) (x : Fin (cond n 1 3)) (y : Fin (cond m 1 3))
    (h : x.val ≤ y.val ∧ y.val ≤ x.val) : x.val ≤ y.val ∧ y.val ≤ x.val := h
"""
    predicates = {
        "interval": "x ∈ Std.Rcc.mk 3 3",
        "intervalProj": "(x ∈ Std.Rcc.mk 3 3) ∧ x < 3",
        "intervalIntro": "x = 3 ∧ x ∈ Std.Rco.mk 3 3",
        "zeroEqTrans": "x ≤ 0 ∧ Nat.succ x = 2",
        "boundsEqTrans": "(x ≤ 3 ∧ 3 ≤ x) ∧ Nat.succ x = 2",
    }
    for suffix, instance in (("Mk", "⟨Nat.le⟩"), ("Id", "(id instLENat)")):
        member = f"@Membership.mem Nat (Std.Rcc Nat) (@Std.Rcc.instMembershipOfLE Nat {instance})"
        predicates["indirectTarget" + suffix] = f"x ≤ 3 ∧ {member} (Std.Rcc.mk 2 2) x"
        predicates["indirectSource" + suffix] = f"{member} (Std.Rcc.mk 3 3) x"
        predicates["indirectPair" + suffix] = f"{member} (Std.Rcc.mk 3 3) x ∧ x ≤ 2"
    return _inspect_synthetic_declarations(decls + "".join(
        f"theorem {name} (x : Nat) (h : {body}) : {body} := h\n" for name, body in predicates.items()))


@pytest.mark.parametrize(("rule", "source", "target", "strict"), [
    ("UNIV_SPECIALIZE", "sliceA", "sliceB", False),
    ("GUARD_DROP", "guardA", "guardB", False),
    ("CONJ_PROJ_LEFT", "projA", "leftB", False),
    ("CONJ_PROJ_RIGHT", "projA", "rightB", False),
    ("EQ_TO_LE", "orderA", "orderB", False),
    ("CONGR_ARG", "predA", "predB", False),
    ("UNIV_SPECIALIZE", "lower", "allLe", True),
    ("GUARD_DROP", "guarded", "equal", True),
    ("CONJ_PROJ_LEFT", "lower", "leftLe", True),
    ("CONJ_PROJ_RIGHT", "lower", "rightLe", True),
    ("EQ_TO_LE", "lower", "equal", True),
    ("CONGR_ARG", "sameLength", "sameList", True),
    ("UNIV_SPECIALIZE", "equal", "allEqual", False),
    ("EQ_TO_LE", "allLe", "allEqual", False),
    ("CONJ_PROJ_LEFT", "allLe", "symmLePair", False),
    ("CONJ_PROJ_LEFT", "equal", "nestedImp", False),
    ("CONJ_PROJ_LEFT", "lower", "strictLT", False),
    ("CONJ_PROJ_LEFT", "lower", "strictGT", False),
    ("CONJ_PROJ_LEFT", "customLit", "customImp", False),
    ("CONJ_PROJ_LEFT", "equal", "customStrict", False),
    ("CONJ_PROJ_LEFT", "equal", "customWeak", False),
    ("CONJ_PROJ_LEFT", "customBounds", "customTrans", False),
    ("CONJ_PROJ_LEFT", "lower", "indirectTargetMk", False),
    ("CONJ_PROJ_LEFT", "lower", "indirectTargetId", False),
    ("CONJ_PROJ_LEFT", "indirectSourceMk", "indirectPairMk", False),
    ("CONJ_PROJ_LEFT", "indirectSourceId", "indirectPairId", False),
    ("CONJ_PROJ_LEFT", "interval", "intervalProj", False),
    ("CONJ_PROJ_LEFT", "equal", "intervalIntro", False),
    ("CONJ_PROJ_LEFT", "zeroUpper", "zeroEqTrans", False),
    ("CONJ_PROJ_LEFT", "transBase", "boundsEqTrans", False),
    ("CONJ_PROJ_LEFT", "dependentLe", "dependentBoth", False),
    ("CONJ_PROJ_LEFT", "transBase", "transImp", False),
    ("CONJ_PROJ_LEFT", "transBase", "transZero", False),
    ("CONJ_PROJ_LEFT", "predBase", "predTransZero", False),
    ("CONJ_PROJ_LEFT", "equal", "quantExists", False),
    ("CONJ_PROJ_LEFT", "equal", "quantExistsOr", False),
    ("GUARD_DROP", "quantExistsGuard", "equal", False),
    ("GUARD_DROP", "quantGuard", "equal", False),
    ("CONJ_PROJ_LEFT", "equal", "quantOr", False),
    ("CONJ_PROJ_LEFT", "equal", "quantIff", False),
    ("EQ_TO_LE", "vecLe", "vecEq", False),
    ("CONJ_PROJ_LEFT", "equal", "leftPair", False),
    ("CONJ_PROJ_RIGHT", "equal", "rightPair", False),
    ("CONGR_ARG", "wrapped", "allEqual", False),
    ("CONGR_ARG", "predZero", "eqZero", False),
    ("CONGR_ARG", "predThree", "equal", False),
    ("EQ_TO_LE", "leTwo", "eqTwo", True),
    ("CONJ_PROJ_LEFT", "leTwo", "redundantOrder", False),
    ("GUARD_DROP", "guardedTwo", "twoLower", False),
    ("GUARD_DROP", "guardedEight", "eightLower", True),
])
def test_v2_posthoc_instantiated_properness_all_six(
        tmp_path, monkeypatch, v2_kernel, v2_synthetic_asts, round2_asts, rule, source, target, strict):
    goals = v2_synthetic_asts | round2_asts
    manifest, kwargs = _release(tmp_path, monkeypatch)
    manifest["arena_a"] = dict(selected=[])
    planning_queries = set()
    joins = []
    check = v2_kernel.check

    def observe(imports, statement, proof, *, positive=False):
        run = census._ACTIVE.get()
        if run and run.phase == "PLANNING" and not positive:
            planning_queries.add(statement)
        return check(imports, statement, proof, positive=positive)

    def prepare(run):
        assert run.phase == "PLANNING"
        inventory = tuple(d for name in (source, target) for d in _formal_demands(goals[name], v2_kernel))
        pairs = formal.plan_v2_formal_pairs(inventory, v2_kernel, audit=joins)
        # Exercise every join before isolating the intended pair for its credit check.
        pair, = (p for p in pairs if p.rule == rule and p.source.origin.client == source
                 and p.source.trace.rule == p.target.trace.rule == "DROP_HYP")
        assert pair.target.origin.client == target
        plan = census._Plan(inventory, (pair,), ())
        return nullcontext((census._Plan((), (), ()), plan, v2_kernel))

    monkeypatch.setattr(v2_kernel, "check", observe)
    monkeypatch.setattr(census, "_prepare_plans", prepare)
    issued = []
    replay = formal.v2_formal_target_exclusion
    certify = formal.certify_instantiated_nonreversibility

    def record_receipt(*args):
        receipt = replay(*args)
        assert receipt and receipt.verified and receipt.neg_rechecked
        issued.append((receipt, args))
        return receipt

    def posthoc(candidate, session):
        assert issued and candidate == issued[0][1][0]
        return certify(candidate, session)

    monkeypatch.setattr(formal, "v2_formal_target_exclusion", record_receipt)
    monkeypatch.setattr(formal, "certify_instantiated_nonreversibility", posthoc)
    result = census.run_v2_one_shot_census(**kwargs)
    events = _events(kwargs)
    assert result["b_status"] == "COMPLETED", events[-1]
    assert len(issued) == 1
    pair = issued[0][1][0]
    carrier = "∃ (u : Nat) (v : Nat), u ≠ v"
    collision = "∃ (u v : Nat), u ≠ v ∧ Nat.pred u = Nat.pred v"
    if source == "sameLength":
        carrier = "∃ (u : (@List Nat)) (v : (@List Nat)), u ≠ v"
        collision = "∃ (u v : List Nat), u ≠ v ∧ List.length u = List.length v"
    assert planning_queries <= {carrier, collision}
    if rule == "CONGR_ARG":
        assert collision in planning_queries
    elif rule == "UNIV_SPECIALIZE":
        assert carrier in planning_queries
    if target in ("eqZero", "eqTwo"):
        assert any(j["rule_kind"] == "GUARD_DROP" and j["target_key"] == pair.target.key
                   and j["rejection_reason"] == "PROPERNESS_UNPROVED" for j in joins)
    gate, = (e for e in events if e["record_type"] == "instantiated_properness")
    assert gate["receipt"]["receipt_id"] == issued[0][0].receipt_id
    assert gate["verified"] is strict
    assert result["arena_b"]["opportunities_total"] == int(strict)
    assert sum(e["record_type"] == "origin_ledger" for e in events) == int(strict)
    assert formal.audit_v2_formal_target_exclusion(*issued[0][1]) == (issued[0][0] if strict else None)
    if strict:
        assert gate["rejection_reason"] is None
        assert gate["classification"] == "BOUNDED_STRUCTURAL_SEPARATION"
        assert gate["sep_prop"].startswith("∃ ")
        if source != "sameLength":
            assert len(gate["countermodel"]["domain"]) in (2, 3)
        assert v2_kernel.check(_B_IMPORTS, gate["sep_prop"], gate["witness_proof"])
    elif source.startswith("quant") or target.startswith("quant"):
        assert gate["rejection_reason"] == "UNPROVED_INSTANTIATED_PROPERNESS"
        assert not gate["sep_prop"] and gate["witness_proof"] is gate["reverse_proof"] is None
    elif target.startswith("indirectTarget"):
        assert gate["rejection_reason"] == "OUTSIDE_CERTIFIED_FRAGMENT"
        assert not gate["sep_prop"] and gate["witness_proof"] is gate["reverse_proof"] is None
    elif (source in {"equal", "allLe", "wrapped", "predZero", "predThree", "vecLe",
                     "indirectSourceMk", "indirectSourceId"}
          or target in {"strictLT", "strictGT", "customImp", "transImp", "customTrans",
                        "transZero", "predTransZero", "intervalProj", "zeroEqTrans", "boundsEqTrans",
                        "dependentBoth"}):
        assert gate["rejection_reason"] == "CONSTRUCTIVE_REVERSE_ALIAS"
        reverse = gate["reverse_proof"]
        assert not formal_maps._UNSAFE.search(reverse)
        assert not any(word in reverse for word in ("Not", "decide", "omega"))
        assert v2_kernel.check(_B_IMPORTS, f"({pair.source.claim}) → ({pair.target.claim})", reverse)
        assert reverse.count("Eq.trans") + reverse.count("Nat.le_trans") <= 1
        if target == "intervalProj":
            assert "And.right (h (Nat.succ r0))" in reverse
        if target.startswith("indirectPair"):
            assert "Nat.le_trans (And.right (h r0)) (And.left (h 2))" in reverse
        if target == "intervalIntro":
            assert reverse.count("And.intro") == reverse.count("Nat.le_of_eq") == 2
        if target in {"zeroEqTrans", "boundsEqTrans"}:
            assert reverse.count("Eq.trans") == 1 and reverse.count("Nat.le_antisymm") == 2
        if target == "dependentBoth":
            assert ("r1", "r0", "r3", "r2") in formal._reverse_instances(pair.mapping, v2_kernel)[-1]
            assert reverse == "fun h r0 r1 r2 r3 => (And.intro (h r0 r1 r2 r3) (h r1 r0 r3 r2))"
        if target in {"nestedImp", "strictLT", "strictGT", "customImp"}:
            assert reverse == "fun h r0 => (And.intro (h r0) (fun _ => (h (Nat.succ r0))))"
        if target == "transImp":
            assert reverse == ("fun h r0 => (And.intro (h r0) (fun _ => "
                               "(Nat.le_trans (And.left (h (Nat.succ r0))) (And.right (h r0)))))")
        if target in {"customStrict", "customWeak"}:
            assert "Nat.le_of_eq (h (Nat.succ r0))" in reverse
        if target in {"customTrans", "transZero", "predTransZero"}:
            assert reverse.count("Nat.le_trans") == 1
        if target in {"transZero", "predTransZero"}:
            assert "Nat.le_antisymm" in reverse and "Nat.zero_le" in reverse
        if target == "vecEq":
            assert formal._reverse_instances(pair.mapping, v2_kernel)[-1] == [
                ("r0", "r0"), ("r0", "r1"), ("r1", "r0"), ("r1", "r1")]
            assert reverse == "fun h r0 r1 => (Nat.le_antisymm (h r0 r1) (h r1 r0))"
    else:
        assert gate["witness_proof"] is None
        assert gate["rejection_reason"] == "UNPROVED_INSTANTIATED_PROPERNESS"


@pytest.mark.parametrize(("source", "target", "operator"), [
    ("∀ x : Nat, x ≤ 03", "∀ x : Nat, x ≤ 03 ∧ (x = 3 → x < 3)", "(h (Nat.succ r0))"),
    ("∀ x : Nat, x ≤ 0", "∀ x : Nat, x = 0", "Nat.zero_le"),
    ("∀ x : Nat, x ≤ 0", "∀ x : Nat, 0 = x", "Nat.zero_le"),
    ("∀ x : Nat, 3 = x", "∀ x y : Nat, x = y", "Eq.trans"),
    ("∀ x y : Nat, x ≤ y", "∀ x : Nat, x ≤ x", "(h r0 r0)"),
    ("∀ x : Nat, x = 3 ∧ 3 ≤ x", "∀ x : Nat, x < 5 → 3 ≤ x ∧ x = 3", "And.right"),
    ("∀ v10 : Nat, v10 = 3",
     "∀ v10 : Nat, v10 = 3 ∧ (forall (v1 : v10 = 3), ∀ (v2 : v10 = 3), Nat.succ v10 = 3)",
     "(fun _ => (fun _ => (h (Nat.succ r0))))"),
])
def test_v2_positive_reverse_grammar(v2_kernel, source, target, operator):
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, source, target, "", "EQ_TO_LE")
    proof = formal.find_constructive_reverse_alias(mapping, v2_kernel)
    assert proof and operator in proof and not formal_maps._UNSAFE.search(proof)
    assert v2_kernel.check(_B_IMPORTS, f"({source}) → ({target})", proof)


@pytest.mark.parametrize("goal", [
    "x < 3", "3 > x", "Nat.lt x 3", "LT.lt x 3", "GT.gt 3 x",
    "@LT.lt Nat instLTNat x 3", "@GT.gt Nat instLTNat 3 x",
])
def test_standard_strict_order_uses_successor_weak_order(v2_kernel, goal):
    op, left, right = formal._positive_parts(goal)
    assert (op, formal._reverse_atom(left, {"x": "r0"}), right) == ("≤", "(Nat.succ r0)", "3")
    mapping = formal_maps.BatteriesPositiveMap(
        _B_IMPORTS, "∀ x : Nat, 3 ≥ x", f"∀ x : Nat, {goal}", "", "CONJ_PROJ_LEFT")
    assert formal.find_constructive_reverse_alias(mapping, v2_kernel) == "fun h r0 => (h (Nat.succ r0))"


@pytest.mark.parametrize(("base", "goal"), [
    ("x ≤ 3 ∧ 3 ≤ x", "@LT.lt Nat (@instLTNat) x x"),
    ("x < 3 ∧ 3 ≤ x", "x < x"),
    ("x ≤ 3 ∧ x = 3", "Nat.succ x ≤ x"),
    ("3 = x ∧ x ≥ 3", "x < x"),
])
def test_nat_transitivity_includes_strict_and_symmetric_equality_facts(v2_kernel, base, goal):
    mapping = formal_maps.BatteriesPositiveMap(
        _B_IMPORTS, f"∀ x : Nat, {base}", f"∀ x : Nat, {goal}", "", "CONJ_PROJ_LEFT")
    proof = formal.find_constructive_reverse_alias(mapping, v2_kernel)
    assert proof and proof.count("Nat.le_trans") == 1
    if "=" in base:
        assert "Nat.le_of_eq (Eq.symm" in proof
    assert v2_kernel.check(_B_IMPORTS, f"({mapping.source}) → ({mapping.target})", proof)


def test_nonstandard_numerals_are_opaque_in_positive_search():
    prefix = "@OfNat.ofNat Nat (nat_lit 3) "
    standard = "instOfNatNat (nat_lit 3)"
    for instance in (standard, f"({standard})", f"(@{standard})"):
        assert formal._reverse_atom(prefix + instance, {}) == "3"
    for instance in ("⟨1⟩", "(instOfNatNat (nat_lit 1))", f"(id ({standard}))"):
        assert formal._reverse_atom(prefix + instance, {}) is None


def test_opaque_goals_and_facts_keep_deduplicated_positive_compositions():
    facts = [("≤", "r0", "3", "p"), ("=", "r0", "3", "q"), (None, None, None, "u")]
    candidates = formal._reverse_steps(facts * 2, "Opaque x", {"x": "r0"})
    steps = [next(candidates) for _ in range(256)]
    assert len(steps) == len(set(steps))
    assert {"p", "q", "u", "(Nat.le_of_eq q)", "(Nat.le_trans p u)",
            "(Eq.trans q u)", "(Nat.le_antisymm p u)"} <= set(steps)
    with pytest.raises(ValueError, match="reverse candidate budget exceeded"):
        next(candidates)


@pytest.mark.parametrize("goal", ["Nat.succ x = 1", "1 = Nat.succ x", "0 = Nat.succ x"])
def test_transitive_order_can_feed_either_side_of_antisymmetry(v2_kernel, goal):
    source = "∀ x : Nat, x ≤ 3 ∧ 3 ≤ x ∧ 1 ≤ x"
    target = f"∀ x : Nat, {goal}"
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, source, target, "", "CONJ_PROJ_LEFT")
    proof = formal.find_constructive_reverse_alias(mapping, v2_kernel)
    assert proof and "Nat.le_antisymm" in proof and proof.count("Nat.le_trans") == 1
    assert ("Nat.zero_le" in proof) == goal.startswith("0")
    assert v2_kernel.check(_B_IMPORTS, f"({source}) → ({target})", proof)


def test_antisymmetry_cannot_consume_two_transitive_bounds():
    facts = [("≤", "r0", "2", "p"), ("≤", "2", "r1", "q"),
             ("≤", "r1", "3", "u"), ("≤", "3", "r0", "v")]
    steps = formal._reverse_steps(facts, "x = y", {"x": "r0", "y": "r1"})
    assert not any(proof.count("Nat.le_trans") > 1 for proof in steps)


def test_level_one_closure_includes_mixed_equalities_and_converted_chains():
    facts = [("=", "a", "b", "p"), ("≤", "b", "c", "q"), ("≤", "c", "b", "r"),
             ("≤", "c", "a", "s")]
    env = {v: v for v in "abc"}
    forward = "(Eq.trans p (Nat.le_antisymm q r))"
    backward = "(Eq.trans (Nat.le_antisymm r q) (Eq.symm p))"
    order = f"(Nat.le_of_eq {forward})"
    for goal, required in [
            ("a = c", {forward, f"(Nat.le_antisymm {order} s)"}),
            ("c = a", {backward, f"(Nat.le_antisymm s {order})"}),
            ("a ≤ c", {order})]:
        candidates = dict(formal._reverse_steps(facts, goal, env, with_steps=True))
        assert required <= candidates.keys()
        assert all(proof.count("Eq.trans") + proof.count("Nat.le_trans") == cost <= 1
                   for proof, cost in candidates.items())


def test_opaque_introduction_shares_candidate_and_transitivity_limits(monkeypatch):
    premises = [("p", 0), ("q", 1), ("r", 1)]
    assert dict(formal._opaque_introductions(premises)) == {
        "(And.intro p p)": 0, "(And.intro p q)": 1, "(And.intro q p)": 1,
        "(And.intro p r)": 1, "(And.intro r p)": 1}
    monkeypatch.setattr(formal, "_REVERSE_CANDIDATE_LIMIT", 2)
    steps = formal._reverse_steps([("=", "a", "b", "p")], "Opaque x", {}, opaque_intro=True)
    assert next(steps) == "p" and next(steps) == "(And.intro p p)"
    with pytest.raises(ValueError, match="reverse candidate budget exceeded"):
        next(steps)


def test_transitivity_budget_is_shared_across_conjuncts(v2_kernel, v2_planned_pairs):
    pair = next(p for p in v2_planned_pairs if p.rule == "CONJ_PROJ_LEFT")
    source = "∀ x : Nat, x ≤ 3 ∧ 3 ≤ x"
    target = "∀ x : Nat, (x ≤ 3 ∧ 3 ≤ x) ∧ (x < x ∧ Nat.succ x = 0)"
    mapping = replace(pair.mapping, source=source, target=target)
    with pytest.raises(ValueError, match="reverse transitivity budget exceeded"):
        formal.find_constructive_reverse_alias(mapping, v2_kernel)
    result = formal.certify_instantiated_nonreversibility(replace(pair, mapping=mapping), v2_kernel)
    assert not result.verified and not result.sep_prop and result.reverse_proof is None


def test_antisymmetry_equality_chain_spends_the_shared_step(v2_kernel):
    mapping = formal_maps.BatteriesPositiveMap(
        _B_IMPORTS, "∀ x : Nat, x ≤ 0", "∀ x : Nat, Nat.succ x = 2 ∧ 1 = Nat.succ x",
        "", "CONJ_PROJ_LEFT")
    with pytest.raises(ValueError, match="reverse transitivity budget exceeded"):
        formal.find_constructive_reverse_alias(mapping, v2_kernel)


def test_reverse_candidate_overflow_abstains_before_separation(monkeypatch, v2_kernel, v2_planned_pairs):
    pair = next(p for p in v2_planned_pairs if p.rule == "CONJ_PROJ_LEFT")
    mapping = replace(pair.mapping, source="∀ x : Nat, x ≤ 3", target="∀ x : Nat, x ≤ 3 ∧ Nat.pred x ≤ 0")
    pair = replace(pair, mapping=mapping)
    assert formal.certify_instantiated_nonreversibility(pair, v2_kernel).verified
    monkeypatch.setattr(formal, "_REVERSE_CANDIDATE_LIMIT", 1)
    result = formal.certify_instantiated_nonreversibility(pair, v2_kernel)
    assert not result.verified and not result.sep_prop and result.reverse_proof is None


@pytest.mark.parametrize("relation", [
    "@LT.lt Nat ⟨Nat.lt⟩ x 3", "@GT.gt Nat ⟨Nat.lt⟩ 3 x",
    "@LE.le Nat ⟨Nat.le⟩ x 3", "@GE.ge Nat ⟨Nat.le⟩ 3 x",
])
def test_custom_order_preserves_direct_kernel_replay(v2_kernel, relation):
    assert formal._positive_parts(relation)[0] is None
    mapping = formal_maps.BatteriesPositiveMap(
        _B_IMPORTS, "∀ x : Nat, x ≤ 3", f"∀ x : Nat, {relation}", "", "CONJ_PROJ_LEFT")
    assert formal.find_constructive_reverse_alias(mapping, v2_kernel)
    assert formal._order_countermodel(mapping, v2_kernel) is None
    assert formal.find_constructive_reverse_alias(
        replace(mapping, source=mapping.target, target=f"∀ x : Nat, ({relation}) ∧ ({relation})"), v2_kernel)


_OPPOSITE_MIN = ("@Min.min Nat (@minOfLe Nat (LE.opposite instLENat) "
                 "(@Std.OppositeOrderInstances.instDecidableLEOpposite Nat instLENat Nat.decLe))")
_HIDDEN_MEMBERSHIP = "Prod.fst (3, @Std.Rcc.instMembershipOfLE Nat (LE.opposite instLENat))"


@pytest.mark.parametrize(("source", "extra", "credited"), [
    ("x ≤ 3", "x = (if x ∈ Std.Rcc.mk 2 2 then 1 else 2)", False),
    ("x = (if x ∈ Std.Rcc.mk 2 2 then 2 else 1)", "x ≤ 1", False),
    ("x ≤ 3", f"x = {_HIDDEN_MEMBERSHIP}", False),
    (f"x = {_HIDDEN_MEMBERSHIP}", "Nat.pred x = 0", False),
    ("x ≤ 3", "x = Prod.fst (3, LE.opposite instLENat)", False),
    ("x ≤ 3", f"x = {_OPPOSITE_MIN} x 2", False),
    (f"x = {_OPPOSITE_MIN} x 2", "x ≤ 1", False),
    ("x ≤ 3", "x = @Min.min Nat (@minOfLe Nat instLENat Nat.decLe) x 2", True),
])
def test_type_directed_endpoints_control_primary_credit(
        tmp_path, monkeypatch, v2_kernel, source, extra, credited):
    goals = _inspect_cuts(source, (extra,))
    for totals, events in _inspected_formal_runs(tmp_path, monkeypatch, v2_kernel, goals):
        gate, = (e for e in events if e["record_type"] == "instantiated_properness")
        assert totals["opportunities_total"] == int(credited)
        assert gate["verified"] is credited
        if credited:
            assert gate["classification"] == "BOUNDED_STRUCTURAL_SEPARATION"
            assert v2_kernel.check(_B_IMPORTS, gate["sep_prop"], "⟨3, by decide⟩")
        else:
            assert gate["rejection_reason"] == "OUTSIDE_CERTIFIED_FRAGMENT"
            assert not gate["sep_prop"] and gate["witness_proof"] is gate["reverse_proof"] is None


@pytest.mark.parametrize("prop", [
    "∀ x : Nat, x = (if x = 3 then 1 else 2)",
    "∀ x : Nat, x = (if h : x ≤ 3 then 1 else 2)",
    "∀ x : Nat, Nat.pred (Nat.succ x) = List.length (List.map (Nat.add 1) [x])",
    "∀ v : Vector Nat 3, v.get 1 = 0",
    "∀ x : Batteries.AssocList Nat Nat, x.length = 0",
])
def test_type_directed_positive_controls(v2_kernel, prop):
    imports = formal.V2_PROPER_IMPORTS["Batteries.Data.AssocList.Lemmas"] if "AssocList" in prop else _B_IMPORTS
    mapping = formal_maps.BatteriesPositiveMap(imports, prop, prop, "", "CONJ_PROJ_LEFT")
    formal._validate_prenex_endpoints(mapping, v2_kernel)


@pytest.mark.parametrize("term", [
    "Function.const (id Prop) (3 : Nat) (@id (id Prop) True)",
    "Function.const (Function.const Nat Prop x) (3 : Nat) (@id (Function.const Nat Prop x) True)",
    "if h : x ∈ Std.Rcc.mk 2 2 then 1 else 2",
])
def test_type_directed_predicates_in_data_and_reducible_types(v2_kernel, term):
    prop = f"∀ x : Nat, x = ({term})"
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, prop, prop, "", "CONJ_PROJ_LEFT")
    assert v2_kernel.canonical(_B_IMPORTS, f"({prop}) = True")
    with pytest.raises(formal._OutsideCertifiedFragment, match="uncertified predicate"):
        formal._validate_prenex_endpoints(mapping, v2_kernel)


@pytest.mark.parametrize("dictionary", ["id instLENat", "id instLTNat", "id (instOfNatNat (nat_lit 3))"])
def test_polymorphic_dictionary_results_are_checked_independently_of_head_bans(
        monkeypatch, v2_kernel, dictionary):
    prop = f"∀ x : Nat, x = Prod.fst (3, {dictionary})"
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, prop, prop, "", "CONJ_PROJ_LEFT")
    monkeypatch.setattr(formal, "_FORBIDDEN_DICTIONARIES", frozenset())
    with pytest.raises(formal._OutsideCertifiedFragment, match="nonstandard Nat instance"):
        formal._validate_prenex_endpoints(mapping, v2_kernel)


def test_type_directed_validation_fails_closed_on_unavailable_signature(
        monkeypatch, v2_kernel, v2_planned_pairs):
    pair = next(p for p in v2_planned_pairs if p.rule == "CONJ_PROJ_LEFT")
    mapping = replace(pair.mapping, source="∀ x : Nat, x ≤ 3", target="∀ x : Nat, x ≤ 3 ∧ x = Nat.pred x")
    signature = formal._constant_signature
    monkeypatch.setattr(formal, "_constant_signature", lambda name, *args:
                        None if name == "Nat.pred" else signature(name, *args))
    result = formal.certify_instantiated_nonreversibility(replace(pair, mapping=mapping), v2_kernel)
    assert not result.verified and result.rejection_reason == "OUTSIDE_CERTIFIED_FRAGMENT"


@pytest.mark.parametrize("body", [
    "x = (@OfNat.ofNat Nat (nat_lit 3) ⟨1⟩)",
    "@LT.lt Nat ⟨Nat.lt⟩ x 3", "@GT.gt Nat ⟨Nat.lt⟩ 3 x",
    "@LE.le Nat ⟨Nat.le⟩ x 3", "@GE.ge Nat ⟨Nat.le⟩ 3 x",
    "Function.const Prop (x = 3) (@LE.le Nat (id instLENat) x 3)",
    "@LE.le (id Nat) ⟨Nat.le⟩ x (3 : Nat)",
    "x = @OfNat.ofNat (Function.const Nat Nat x) (nat_lit 3) ⟨(1 : Nat)⟩",
    # All of these have a certified Eq head. None needs a comparison head.
    "x = Prod.fst (3, LE.mk Nat.le)",
    "x = Prod.fst (3, LT.mk Nat.lt)",
    "x = Prod.fst (3, @OfNat.mk Nat (nat_lit 3) (1 : Nat))",
    "x = Prod.fst (3, id instLENat)",
    "x = (let d := id instLTNat; Prod.fst (3, d))",
    "x = (fun y : Nat => Prod.fst (y, id (instOfNatNat (nat_lit 3)))) 3",
    "x = Prod.fst (3, id (LE Nat))",
    "x = Prod.fst (3, id (LT Nat))",
    "x = Prod.fst (3, id (OfNat Nat 3))",
])
def test_custom_nat_instances_block_separation_even_if_search_misses(
        monkeypatch, v2_kernel, v2_planned_pairs, body):
    pair = next(p for p in v2_planned_pairs if p.rule == "CONJ_PROJ_LEFT")
    monkeypatch.setattr(formal, "find_constructive_reverse_alias", lambda *_: None)
    prop = f"∀ x : Nat, {body}"
    assert v2_kernel.canonical(_B_IMPORTS, f"({prop}) = True")
    for side in ("source", "target"):
        mapping = replace(pair.mapping, **{side: prop})
        with pytest.raises(ValueError):
            formal._validate_prenex_endpoints(mapping, v2_kernel)
        result = formal.certify_instantiated_nonreversibility(replace(pair, mapping=mapping), v2_kernel)
        assert not result.verified and not result.sep_prop and result.reverse_proof is None
        assert result.rejection_reason == "OUTSIDE_CERTIFIED_FRAGMENT"


@pytest.mark.parametrize("body", [
    "x ∈ Std.Rcc.mk 2 3",
    "¬ (x ∈ Std.Rco.mk 2 3)",
    "x ≤ 3 ∧ (x = 1 ∨ List.Mem x [2, 3])",
    "x ≤ 3 ↔ Function.const Prop (x = 3) True",
    "(∀ _h : id (x = 3), x < 5) ∨ False",
    "x = 3 → id (x ≤ 5)",
])
def test_opaque_predicate_heads_abstain_on_either_side_without_a_reverse(
        monkeypatch, v2_kernel, v2_planned_pairs, body):
    pair = next(p for p in v2_planned_pairs if p.rule == "CONJ_PROJ_LEFT")
    monkeypatch.setattr(formal, "find_constructive_reverse_alias", lambda *_: None)
    prop = f"∀ x : Nat, {body}"
    assert v2_kernel.canonical(_B_IMPORTS, f"({prop}) = True")
    for side in ("source", "target"):
        mapping = replace(pair.mapping, **{side: prop})
        result = formal.certify_instantiated_nonreversibility(replace(pair, mapping=mapping), v2_kernel)
        assert result.rejection_reason == "OUTSIDE_CERTIFIED_FRAGMENT"
        assert not result.verified and not result.sep_prop and result.reverse_proof is None


@pytest.mark.parametrize("body", [
    "x ≤ (@OfNat.ofNat Nat (nat_lit 3) ⟨1⟩)",
    "x = (@OfNat.ofNat Nat (nat_lit 3) (id (instOfNatNat (nat_lit 3))))",
    "@Eq Bool true false", "@Ne Bool true false", "@LE.le Nat (id instLENat) x 3",
    "@GT.gt Nat (id instLTNat) 3 x",
])
def test_order_compiler_requires_exact_carriers_and_instances(v2_kernel, body):
    expr = formal._endpoint_expr(f"∀ x : Nat, {body}", _B_IMPORTS, v2_kernel)
    with pytest.raises(ValueError, match="outside the order fragment"):
        formal._order_formula(expr, {0})


@pytest.mark.parametrize("matrix", [
    "(∀ i : Fin 2, i.val ≤ x) → x = 3",
    "x = 3 → ∀ i : Fin 2, i.val ≤ x",
    "(∀ i : Fin 2, x = i.val) ∨ x = 1",
    "x = 1 ↔ (∀ i : Fin 2, x = i.val)",
    "¬ (∀ i : Fin 2, x = i.val)",
    "x = 3 ∧ (∀ _ : id Nat, x = 3)",
    "x = 3 ∧ (∀ _ : Unit, x = 3)",
    "x = 3 ∧ (∀ _ : Fin x, x = 3)",
    "x = 3 ∧ (∀ _ : Type, x = 3)",
    "x = 3 ∧ (∀ h : x = 3, True → h = h)",
    "x = 3 ∧ (∀ h : x = 3, (fun _ : Nat => h = h) x)",
    "Function.const Prop (x = 3) (∀ _ : List Nat, True)",
    "(fun (_ : Nat) => ∀ _ : Bool, x = 3) x",
    "¬ (@Exists Bool (LT.lt (Nat.beq x 0)))",
    "x = 3 ↔ (∃ i : Fin 2, i.val = x)",
    "Function.const Prop (x = 3) (@Exists Bool (LT.lt true))",
    "Function.const Type (x = 3) (Sigma (fun _ : Nat => Nat))",
    "Function.const Type (x = 3) (PSigma (fun _ : Nat => Nat))",
    "Function.const Type (x = 3) (Subtype (fun _ : Nat => True))",
])
def test_nested_quantifiers_anywhere_in_either_endpoint_abstain(
        v2_kernel, v2_planned_pairs, matrix):
    pair = next(p for p in v2_planned_pairs if p.rule == "CONJ_PROJ_LEFT")
    prop = f"∀ x : Nat, {matrix}"
    assert v2_kernel.canonical(_B_IMPORTS, f"({prop}) = True")
    for side in ("source", "target"):
        mapping = replace(pair.mapping, **{side: prop})
        with pytest.raises(ValueError, match="unsupported nested quantifier"):
            formal._validate_prenex_endpoints(mapping, v2_kernel)
        result = formal.certify_instantiated_nonreversibility(replace(pair, mapping=mapping), v2_kernel)
        assert not result.verified and not result.sep_prop and not result.reverse_proof


def test_prenex_validation_accepts_unused_data_prefix_and_nested_propositional_arrows(v2_kernel):
    source = "∀ (_u : Unit) (x : Nat), (x = 3 → x < 5) → x ≤ 3"
    target = "∀ x : Nat, x = 3 ∧ ((∀ _h : x = 3, x < 5) ∨ ¬ (x = 1 → x < 2))"
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, source, target, "", "CONJ_PROJ_LEFT")
    formal._validate_prenex_endpoints(mapping, v2_kernel)
    indexed = "∀ (n : Nat) (v : Vector Nat n) (i : Fin n), v.get i ≤ i.val"
    formal._validate_prenex_endpoints(replace(mapping, source=indexed), v2_kernel)
    certified = ("∀ x : Nat, ([x].Perm [3] ↔ x ≠ 2) ∧ (True ∨ False) ∧ "
                 "(Nat.le x 2 → Nat.lt x 3) ∧ x ≥ 2 ∧ 3 > x")
    formal._validate_prenex_endpoints(replace(mapping, source=certified), v2_kernel)


def test_v2_dependent_conjunct_abstains_before_pointwise_separation(v2_kernel, v2_planned_pairs):
    pair = next(p for p in v2_planned_pairs if p.rule == "CONJ_PROJ_LEFT")
    mapping = replace(pair.mapping, source="∀ x : Nat, x = 3",
                      target="∀ x : Nat, x = 3 ∧ (∀ i : Fin 2, x = i.val)")
    _, sep_prop = formal._pointwise_separation(mapping)
    assert v2_kernel.check(_B_IMPORTS, sep_prop, "⟨3, by decide⟩")
    result = formal.certify_instantiated_nonreversibility(replace(pair, mapping=mapping), v2_kernel)
    assert not result.verified and not result.sep_prop


@pytest.mark.parametrize(("domain", "body", "expected"), [
    ("id Nat", "x = 3", ("r0", "3", "(Nat.succ r0)")),
    ("id Bool", "x = true", ("r0", "true")),
    ("id (List Nat)", "x = []", ("r0", "[]")),
])
def test_v2_reverse_ground_choices_for_reducible_domains(v2_kernel, domain, body, expected):
    prop = f"∀ x : {domain}, {body}"
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, prop, prop, "", "EQ_TO_LE")
    assert formal._reverse_instances(mapping, v2_kernel)[-1] == [(x,) for x in expected]


def test_v2_reverse_defeq_preserves_dependent_scope(v2_kernel):
    source = "∀ (n : Nat) (x : Fin n) (y : Fin (n + 0)), x.val ≤ y.val"
    target = "∀ (m : Nat) (u : Fin m) (v : Fin (m + 0)), u.val = v.val"
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, source, target, "", "EQ_TO_LE")
    assert ("r0", "r2", "r1") in formal._reverse_instances(mapping, v2_kernel)[-1]
    assert formal.find_constructive_reverse_alias(mapping, v2_kernel) == (
        "fun h r0 r1 r2 => (Nat.le_antisymm (h r0 r1 r2) (h r0 r2 r1))")


def test_v2_dependent_budget_only_counts_compatible_complete_tuples(v2_kernel):
    prop = "∀ (n m k : Bool) (x y z : Fin (cond n 1 3)), x.val ≤ y.val"
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, prop, prop, "", "EQ_TO_LE")
    # The static product has 3**6 tuples. Only n := n admits a Fin argument.
    instances = formal._reverse_instances(mapping, v2_kernel)[-1]
    assert len(instances) == len(set(instances)) == 3**5
    assert {args[0] for args in instances} == {"r0"}


def test_v2_reverse_budget_counts_all_defeq_permutations(v2_kernel, v2_planned_pairs):
    pair = next(p for p in v2_planned_pairs if p.rule == "EQ_TO_LE")

    def mapping_for(extra):
        prefix = f"∀ (a : Fin 2) (b : Fin (Nat.succ 1)) (c : Fin (1 + 1)) (d : Fin (2 + 0)){extra}, "
        return replace(pair.mapping, source=prefix + "a.val ≤ b.val", target=prefix + "a.val = b.val")

    assert len(formal._reverse_instances(mapping_for(""), v2_kernel)[-1]) == 256
    over = mapping_for(" (e : Fin (0 + 2))")
    with pytest.raises(ValueError, match="budget exceeded"):
        formal._reverse_instances(over, v2_kernel)
    result = formal.certify_instantiated_nonreversibility(replace(pair, mapping=over), v2_kernel)
    assert not result.verified and not result.sep_prop


def test_v2_order_countermodel_independently_blocks_missed_alias(
        monkeypatch, v2_kernel, v2_planned_pairs):
    pair = next(p for p in v2_planned_pairs if p.rule == "UNIV_SPECIALIZE"
                and p.source.origin.client == "equal" and p.target.origin.client == "allEqual")
    monkeypatch.setattr(formal, "find_constructive_reverse_alias", lambda *_: None)
    result = formal.certify_instantiated_nonreversibility(pair, v2_kernel)
    assert not result.verified and result.countermodel is None
    assert v2_kernel.check(_B_IMPORTS, result.sep_prop, "⟨3, 0, by decide⟩")


_EQUALITY_CUTS = ("2", "Nat.succ (Nat.succ Nat.zero)", "1 + 1", "Nat.max 1 2",
                  "Nat.min 2 3", "1 + (id 1)", "1 <<< 1")


@pytest.mark.parametrize(("relation", "cuts"), [
    ("x ≤", ("1", "2", "Nat.succ Nat.zero", "Nat.succ (Nat.succ Nat.zero)", "1 + 1")),
    ("Nat.succ x =", _EQUALITY_CUTS),
])
def test_v2_arithmetic_threshold_spellings_share_one_credit(v2_planned_pairs, relation, cuts):
    pair = next(p for p in v2_planned_pairs if p.rule == "CONJ_PROJ_LEFT")
    a = replace(pair.source, claim="∀ x : Nat, x = 4")
    rows = []
    for i, cut in enumerate(cuts):
        b = replace(pair.target, claim=f"∀ x : Nat, x = 4 ∧ {relation} {cut}")
        ladder = formal.formal_ladder_key(replace(pair, source=a, target=b))
        row = _incidence(_B_MODULE, i, ladder=ladder, rule=pair.rule)
        row.update(source_semantic_key=formal_maps.claim_id(a.claim),
                   target_semantic_key=formal_maps.claim_id(b.claim))
        rows.append(row)
    ledger, totals = _ledger(rows)
    reverse, reversed_totals = _ledger(reversed(rows))
    assert totals == reversed_totals
    assert ledger.semantic_ledger == reverse.semantic_ledger
    assert ledger.secondary_ladders == reverse.secondary_ladders
    assert totals["opportunities_total"] == 1 and len(ledger.secondary_ladders) == len(cuts) - 1


def _inspected_formal_runs(tmp_path, monkeypatch, v2_kernel, goals):
    def prepare(run):
        assert run.phase == "PLANNING"
        inventory = tuple(d for goal in goals.values() for d in _formal_demands(goal, v2_kernel))
        if reverse:
            inventory = inventory[::-1]
        pairs = formal.plan_v2_formal_pairs(inventory, v2_kernel)
        plan = census._Plan(inventory, pairs[::-1] if reverse else pairs, ())
        return nullcontext((census._Plan((), (), ()), plan, v2_kernel))

    runs = []
    for reverse in (False, True):
        root = tmp_path / str(reverse)
        root.mkdir()
        manifest, kwargs = _release(root, monkeypatch)
        manifest["arena_a"] = dict(selected=[])
        monkeypatch.setattr(census, "_prepare_plans", prepare)
        result = census.run_v2_one_shot_census(**kwargs)
        events = _events(kwargs)
        assert result["b_status"] == "COMPLETED", events[-1]
        runs.append((result["arena_b"], [e for e in events if e["phase"] == "arena_b"]))
    ledgers = [next(e for e in events if e["record_type"] == "semantic_ledger") for _, events in runs]
    assert ledgers[0] == ledgers[1]
    return runs


def test_v2_failed_guard_still_settles_shared_target(tmp_path, monkeypatch, v2_kernel):
    goals = _inspect_synthetic_declarations("""
theorem taut (x : Nat) (h : x = 3) (_ : x ≤ x*x) : x = 3 := h
theorem genuine (x : Nat) (h : x = 3) (_ : x < 5) : x = 3 := h
theorem shared (x : Nat) (h : x = 3) : x = 3 := h
""")
    for totals, events in _inspected_formal_runs(tmp_path, monkeypatch, v2_kernel, goals):
        sources = {e["order"]: e["source_origin"]["client"] for e in events
                   if e["record_type"] == "source_settled"}
        lookups = [e for e in events if e["record_type"] == "target_lookup"]
        assert len({e["target_semantic_key"] for e in lookups}) == 1
        assert [sources[e["order"]] for e in lookups] == ["taut", "genuine"]
        assert [e["rejection_reason"] for e in lookups] == [None, "TARGET_ALREADY_SETTLED"]
        exclusion, = (e for e in events if e["record_type"] == "verified_exclusion")
        assert exclusion["sequence"] < lookups[1]["sequence"]
        assert [(sources[e["order"]], e["verified"], e["rejection_reason"]) for e in events
                if e["record_type"] == "instantiated_properness"] == [
            ("taut", False, "UNPROVED_INSTANTIATED_PROPERNESS")]
        assert not any(e["record_type"] == "origin_ledger" for e in events)
        assert totals["opportunities_total"] == 0


def test_phase2_trace_is_identical_for_accept_reject_and_real_auditors(tmp_path, monkeypatch, v2_kernel):
    goals = _inspect_synthetic_declarations("""
theorem taut (x : Nat) (h : x = 3) (_ : x ≤ x*x) : x = 3 := h
theorem genuine (x : Nat) (h : x = 3) (_ : x < 5) : x = 3 := h
theorem shared (x : Nat) (h : x = 3) : x = 3 := h
theorem bounded (x : Nat) (h : x ≤ 3) : x ≤ 3 := h
theorem stronger (x : Nat) (h : x ≤ 3 ∧ x ≤ 2) : x ≤ 3 ∧ x ≤ 2 := h
theorem valid (x : Nat) (h : x ≤ x*x) : x ≤ x*x := h
theorem extra (x : Nat) (h : x ≤ x*x ∧ x ≤ 2) : x ≤ x*x ∧ x ≤ 2 := h
""")
    inventory = tuple(d for goal in goals.values() for d in _formal_demands(goal, v2_kernel)
                      if d.trace.rule == "DROP_HYP")
    joins = []
    schedule = {("taut", "shared"), ("genuine", "shared"), ("bounded", "stronger"), ("valid", "extra")}
    pairs = tuple(p for p in formal.plan_v2_formal_pairs(inventory, v2_kernel, audit=joins)
                  if (p.source.origin.client, p.target.origin.client) in schedule)
    assert len(pairs) == len(schedule)
    plan = census._Plan(inventory, pairs, (), tuple(joins))
    real = formal.certify_instantiated_nonreversibility
    prefixes, totals = [], []
    for name, forced in (("accept", True), ("reject", False), ("mixed", None)):
        root = tmp_path / name
        root.mkdir()
        manifest, kwargs = _release(root, monkeypatch)
        manifest["arena_a"] = dict(selected=[])
        monkeypatch.setattr(census, "_prepare_plans",
                            lambda _: nullcontext((census._Plan((), (), ()), plan, v2_kernel)))

        def audit(pair, session):
            assert b'"phase2_trace_sealed"' in (kwargs["root"] / census.AUDITOR_FILE).read_bytes()
            return real(pair, session) if forced is None else (forced, "", None)

        monkeypatch.setattr(formal, "certify_instantiated_nonreversibility", audit)
        result = census.run_v2_one_shot_census(**kwargs)
        events = _events(kwargs)
        assert result["b_status"] == "COMPLETED", events[-1]
        totals.append(result["arena_b"]["opportunities_total"])
        seal, = (e for e in events if e["record_type"] == "phase2_trace_sealed")
        assert seal["verified_exclusions"] == 2
        prefix = events[:seal["sequence"]]
        assert {e["record_type"] for e in events[len(prefix):]} <= {
            "instantiated_properness", "origin_ledger", "semantic_ledger"}
        assert {e["record_type"] for e in prefix} >= {
            "inventory", "formal_join", "pair_plan", "proof_attempt", "no_source_witness",
            "source_settled", "target_lookup", "verified_exclusion"}
        assert sum(e.get("rejection_reason") == "TARGET_ALREADY_SETTLED" for e in prefix) == 1
        assert not any(e["record_type"] == "instantiated_properness" for e in prefix)
        lines = (kwargs["root"] / census.AUDITOR_FILE).read_bytes().splitlines(keepends=True)
        assert sha256(b"".join(lines[:len(prefix)-1])).hexdigest() == seal["prefix_sha256"]
        prefixes.append(lines[:len(prefix)])
    assert prefixes[0] == prefixes[1] == prefixes[2]
    assert totals == [2, 0, 1]


def test_v2_inspected_equality_cuts_share_one_primary_in_both_orders(tmp_path, monkeypatch, v2_kernel):
    # A universal equality would constructively imply every literal cut.
    declarations = ["theorem boundedFour (x : Nat) (h : x ≤ 4) : x ≤ 4 := h"]
    for i, cut in enumerate(_EQUALITY_CUTS):
        body = f"x ≤ 4 ∧ Nat.succ x = ({cut})"
        declarations.append(f"theorem cut{i} (x : Nat) (h : {body}) : {body} := h")
    goals = _inspect_synthetic_declarations("\n".join(declarations))
    for totals, events in _inspected_formal_runs(tmp_path, monkeypatch, v2_kernel, goals):
        assert {e["target_origin"]["client"] for e in events if e["record_type"] == "target_lookup"} == {
            f"cut{i}" for i in range(len(_EQUALITY_CUTS))}
        assert totals["opportunities_total"] == totals["distinct_witnesses"] == 1
        # The worker already identifies 1 + 1 and 1 + (id 1) as the same target.
        assert sum(e.get("rejection_reason") == "TARGET_ALREADY_SETTLED" for e in events) == 1
        assert totals["secondary_ladder_variants"] == len(_EQUALITY_CUTS) - 2


def _inspect_cuts(source, comparisons):
    declarations = [f"theorem baseEq (x : Nat) (h : {source}) : {source} := h"]
    for i, comparison in enumerate(comparisons):
        body = f"{source} ∧ {comparison}"
        declarations.append(f"theorem cut{i} (x : Nat) (h : {body}) : {body} := h")
    return _inspect_synthetic_declarations("\n".join(declarations))


def _inspected_cut_runs(tmp_path, monkeypatch, v2_kernel, source, comparisons):
    goals = _inspect_cuts(source, comparisons)
    for totals, events in _inspected_formal_runs(tmp_path, monkeypatch, v2_kernel, goals):
        lookups = [e for e in events if e["record_type"] == "target_lookup"]
        assert {e["target_origin"]["client"] for e in lookups} == {f"cut{i}" for i in range(len(comparisons))}
        ledger, = (e for e in events if e["record_type"] == "semantic_ledger")
        assert len(ledger["primary"]) == totals["opportunities_total"]
        assert totals["per_rule_kind"] == {"CONJ_PROJ_LEFT": totals["opportunities_total"]}
        yield totals, lookups


_FUNCTION_TWO = "id (Function.const Nat Nat.add 0) 1 1"
_LARGE_NAT_CUTS = ("2147483648", "1 <<< 31", "Nat.shiftLeft 1 31", "2 ^ 31")
_NAT_BOUNDARY_CUTS = ("2 ^ 4096", "1 <<< 4096", "(1 <<< 4097) / 2")
_NAT_OVERFLOW_CUTS = ("1 <<< 4097", "(1 <<< 4095) * 4")
_NAT_PRODUCT_CUTS = (" * ".join(["(1 <<< 4000)"] * 4), "1 <<< 16000")


def _nat_operand(term):
    eq = formal.v2_canonical_batteries_claim(f"({term}) = (0 : Nat)", _B_IMPORTS)
    return formal._expr_spine(eq)[-1][-2]


@pytest.mark.parametrize(("source", "comparisons", "abstain", "ladders"), [
    *(("x ≤ 3", tuple(context.format(cut) for cut in ("2", _FUNCTION_TWO)), {1}, 1) for context in (
        "(x - 1) + 1 = ({})", "Nat.ble ((x - 1) + 1) ({}) = true",
        "List.map (Nat.add ({})) [x] = []", "List.map (Nat.ble ({})) [x] = []")),
    ("x ≤ 3", ("(x - 1) + 1 = 2", "(x - 1) + 1 = id Nat.add 1 1"), {1}, 1),
    ("x ≤ 3", ("Nat.ble ((x - 1) + 1) 2 = true", "Nat.ble ((x - 1) + 1) (id Nat.add 1 1) = true"), {1}, 1),
    *(("x ≤ 3", (f"List.map (Nat.{op} 2) [x] = []",
                 f"List.map (Nat.{op} (1 + 1)) [x] = []",
                 f"List.map (Nat.{op} (Nat.succ (Nat.succ Nat.zero))) [x] = []",
                 f"List.map (Nat.{op} (id Nat.add 1 1)) [x] = []",
                 f"List.map (id (Nat.{op} (1 + 1))) [x] = []"), {3, 4}, 1) for op in ("add", "ble")),
    *(("x ≤ 4", (f"List.map (Nat.{op} 1) [x] = []", f"List.map (id (Nat.{op} 1)) [x] = []",
                 f"List.map (id Nat.{op} 1) [x] = []"), {1, 2}, 1) for op in ("add", "ble")),
    *(("x ≤ 4", (f"List.map ({fn.format(1)}) [x] = []", f"List.map ({fn.format(2)}) [x] = []"), {0, 1}, 2)
      for fn in ("id (Nat.add {})", "id (Nat.ble {})", "id Nat.add {}")),
])
def test_v2_implicit_function_types_preserve_cut_shapes_but_abstain(
        tmp_path, monkeypatch, v2_kernel, source, comparisons, abstain, ladders):
    # Applying id to a function inserts a nested data forallE in its implicit
    # type. Check the original ladder grouping independently of that credit veto.
    goals = _inspect_cuts(source, comparisons)
    cuts = {f"cut{i}" for i in range(len(comparisons))}
    demands = [d for name in cuts for d in _formal_demands(goals[name], v2_kernel)
               if d.trace.rule == "DROP_HYP"]
    assert len(demands) == len(cuts)
    assert len({formal.digest(formal._threshold_shape(d)) for d in demands}) == ladders
    withheld = {f"cut{i}" for i in abstain}
    for totals, events in _inspected_formal_runs(tmp_path, monkeypatch, v2_kernel, goals):
        lookups = [e for e in events if e["record_type"] == "target_lookup"]
        assert all(e["rejection_reason"] is None for e in lookups)
        clients = {e["order"]: e["target_origin"]["client"] for e in lookups}
        assert set(clients.values()) == cuts
        gates = [e for e in events if e["record_type"] == "instantiated_properness"]
        assert {clients[e["order"]] for e in gates if e["verified"]} == cuts - withheld
        assert {clients[e["order"]] for e in gates if not e["verified"]} == withheld
        for gate in gates:
            if not gate["verified"]:
                assert gate["rejection_reason"] == "UNPROVED_INSTANTIATED_PROPERNESS"
                assert not gate["sep_prop"] and gate["reverse_proof"] is None
        primary = int(bool(cuts - withheld))
        assert totals["opportunities_total"] == totals["distinct_witnesses"] == primary
        assert totals["per_rule_kind"] == ({"CONJ_PROJ_LEFT": 1} if primary else {})
        assert totals["secondary_ladder_variants"] == len(cuts - withheld) - primary
        ledger, = (e for e in events if e["record_type"] == "semantic_ledger")
        assert len(ledger["primary"]) == primary


@pytest.mark.parametrize(("comparisons", "credits"), [
    *((tuple(f"List.map (Nat.{op} ({cut})) [x] = []" for cut in cuts), credits)
      for op in ("add", "ble") for cuts, credits in (
          (_LARGE_NAT_CUTS, 1), (("2 ^ 31", "2 ^ 31 + 1"), 2),
          (_NAT_OVERFLOW_CUTS, 1), (_NAT_PRODUCT_CUTS, 1), (_NAT_BOUNDARY_CUTS, 1),
          (("2 ^ 4096", "2 ^ 4096 - 1"), 2), (("2 ^ 4096", "1 <<< 4097"), 2))),
    *(((f"List.map (Nat.{op} 1) [x] = []", f"List.map (Nat.{op} 2) [x] = []"), 2)
      for op in ("add", "ble")),
])
def test_v2_inspected_closed_cuts_and_captured_values_in_both_orders(
        tmp_path, monkeypatch, v2_kernel, comparisons, credits):
    for totals, lookups in _inspected_cut_runs(tmp_path, monkeypatch, v2_kernel, "x ≤ 3", comparisons):
        assert all(e["rejection_reason"] is None for e in lookups)
        assert totals["distinct_witnesses"] == 1
        assert totals["opportunities_total"] == credits
        assert totals["secondary_ladder_variants"] == len(comparisons) - credits


@pytest.mark.parametrize("op", ["add", "ble"])
def test_v2_inspected_unreduced_nat_captures_share_one_primary_in_both_orders(
        tmp_path, monkeypatch, v2_kernel, op):
    cuts = ("1 + 1", "Nat.succ (Nat.succ Nat.zero)")
    captures = tuple(_nat_operand(cut) for cut in cuts)
    assert captures[0] != captures[1]
    monkeypatch.setattr(formal, "_eval_closed_nat", lambda expr, imports: None)
    for expr in captures:
        assert formal._canonical_partial(expr, _B_IMPORTS, nat_arg=True) == "<NAT_CONST>"
    comparisons = tuple(f"List.map (Nat.{op} ({cut})) [x] = []" for cut in cuts)
    for totals, lookups in _inspected_cut_runs(tmp_path, monkeypatch, v2_kernel, "x ≤ 3", comparisons):
        assert all(e["rejection_reason"] is None for e in lookups)
        assert totals["opportunities_total"] == totals["secondary_ladder_variants"] == 1


@pytest.mark.parametrize(("source", "comparisons", "settled"), [
    ("x ≤ 4", ("x = 0", "x - 0 = 0", "Nat.sub x 0 = 0", "Nat.sub (x + 0) 0 = 0"), 0),
    ("x ≤ 4", ("Nat.pred x = 0", "x - 1 = 0", "Nat.sub (x + 1) 2 = 0", "Nat.pred (x - 0) = 0"), 0),
    ("x ≤ 4", ("Nat.pred x = 1", "x - 1 = 1", "x = 2"), 0),
    ("x ≤ 4", ("x - 1 = 1", "(x - 1) + 0 = 1"), 0),
    ("x ≤ 4", ("x - 1 = 1", "(x - 1) + 1 = 2"), 0),
    ("x ≤ 4", ("x - 1 = 0", "(x - 1) + 1 = 1"), 0),
    ("x ≤ 4", ("Nat.ble (x - 1) 1 = true", "Nat.ble ((x - 1) + 1) 2 = true"), 0),
    ("x ≤ 4", ("Nat.ble (x - 1) 0 = true", "Nat.ble ((x - 1) + 1) 1 = true"), 0),
    ("x ≤ 4", ("Nat.pred (Nat.pred x) = 0", "Nat.pred (Nat.pred x + 0) = 0"), 0),
    ("x ≤ 4", ("x - 2 = 0", "((x - 1) + 2) - 3 = 0"), 0),
    *(("x ≤ 4", (f"Nat.{op} x 1 = true", f"Nat.{op} (x + 1) 2 = true"), 0)
      for op in ("ble", "blt", "beq")),
    # The worker already identifies the first, third and fourth targets.
    ("x ≤ 4", ("Nat.pred (x + 1) = 0", "Nat.pred (Add.add x 1) = 0",
               "Nat.pred (Nat.succ x) = 0", "x = 0"), 2),
    ("x ≤ 4", ("(x + x) + 1 = 0", "x + (x + 1) = 0", "(x + 1) + x = 0", "1 + (x + x) = 0"), 0),
    ("x ≤ 4", ("(x + 2) - 1 = 0", "Nat.pred (x + 2) = 0", "x + 1 = 0"), 0),
    ("x ≤ 4", ("x + 1 = 0", "Nat.succ x = 0"), 0),
    ("x ≤ 4", ("x + 1 = 0", "Nat.succ x = 0", "1 + x = 0", "Add.add x 1 = 0",
               "x + (0 + 1) = 0", "Nat.succ (x + 0) = 0"), 0),
    ("x ≤ 4", ("Add.add x 1 = 2", "x + 1 = 2"), 0),
    ("x ≤ 1", ("x + 1 ≥ 2", "2 ≤ x + 1"), 0),
    ("x ≤ 1", ("x + 1 > 2", "2 < x + 1"), 0),
    ("x ≤ 4", ("x + 1 = 2", "x + 1 = 1 + 1", "1 + x = 2", "Nat.succ x = 2"), 0),
    # At x = 0 each inequality fails, so the projection genuinely loses information.
    ("x ≤ 1", ("x + 1 ≥ 2", "x + 1 ≥ 1 + 1"), 0),
    ("x ≤ 1", ("x + 1 > 2", "x + 1 > 1 + 1"), 0),
])
def test_v2_additive_cuts_share_one_primary_in_both_orders(
        tmp_path, monkeypatch, v2_kernel, source, comparisons, settled):
    for totals, lookups in _inspected_cut_runs(tmp_path, monkeypatch, v2_kernel, source, comparisons):
        assert sum(e["rejection_reason"] == "TARGET_ALREADY_SETTLED" for e in lookups) == settled
        assert totals["opportunities_total"] == totals["distinct_witnesses"] == 1
        assert totals["secondary_ladder_variants"] == len(comparisons) - 1 - settled


@pytest.mark.parametrize("comparisons", [
    ("x = 0", "Nat.pred x = 0", "(x - 1) + 1 = 0"),
    ("(x - 1) + 1 = 0", "x - 1 = 0"),
    ("Nat.ble (x - 1) 0 = true", "Nat.ble x 0 = true"),
    ("Nat.ble (x + 1) 0 = true", "Nat.ble x 0 = true"),
    *((f"List.map (Nat.{op} 1) [x] = []", f"List.map (Nat.{op} 2) [x] = []")
      for op in ("add", "ble", "blt", "beq")),
])
def test_v2_inspected_zero_boundaries_and_partial_comparisons_stay_distinct(
        tmp_path, monkeypatch, v2_kernel, comparisons):
    for totals, lookups in _inspected_cut_runs(tmp_path, monkeypatch, v2_kernel, "x ≤ 4", comparisons):
        assert all(e["rejection_reason"] is None for e in lookups)
        assert totals["opportunities_total"] == len(comparisons)
        assert totals["secondary_ladder_variants"] == 0


@pytest.mark.parametrize("variant", ["predecessor", "successor", "reordered"])
def test_v2_equivalent_inspected_targets_share_one_primary(tmp_path, monkeypatch, v2_kernel, variant):
    if variant == "reordered":
        declarations = """
theorem srcXY (x y : Nat) (h : x+y ≤ 4) : x+y ≤ 4 := h
theorem srcYX (y x : Nat) (h : x+y ≤ 4) : x+y ≤ 4 := h
theorem cutXY (x y : Nat) (h : x+y ≤ 4 ∧ x ≤ 2) : x+y ≤ 4 ∧ x ≤ 2 := h
theorem cutYX (y x : Nat) (h : x+y ≤ 4 ∧ x ≤ Nat.max 1 2) : x+y ≤ 4 ∧ x ≤ Nat.max 1 2 := h
"""
    else:
        cut = ("Nat.pred (Nat.succ x) = Nat.max 1 2" if variant == "predecessor"
               else "Nat.succ x = Nat.succ (Nat.max 1 2)")
        declarations = f"""
theorem boundedFour (x : Nat) (h : x ≤ 4) : x ≤ 4 := h
theorem plain (x : Nat) (h : x ≤ 4 ∧ x = 2) : x ≤ 4 ∧ x = 2 := h
theorem wrapped (x : Nat) (h : x ≤ 4 ∧ {cut}) : x ≤ 4 ∧ {cut} := h
"""
    goals = _inspect_synthetic_declarations(declarations)
    for totals, events in _inspected_formal_runs(tmp_path, monkeypatch, v2_kernel, goals):
        assert totals["opportunities_total"] == totals["secondary_ladder_variants"] == 1
        assert totals["per_rule_kind"] == {"CONJ_PROJ_LEFT": 1}
        assert len({e["incidence"]["target_origin"]["client"] for e in events
                    if e["record_type"] == "origin_ledger"}) == 2


@pytest.mark.parametrize("op", ["=", "≤", "<", "≥", ">"])
@pytest.mark.parametrize("reverse", [False, True])
def test_v2_successor_cancellation_stops_at_zero(v2_planned_pairs, op, reverse):
    demand = v2_planned_pairs[0].target

    def shape(term, cut):
        left, right = (cut, term) if reverse else (term, cut)
        return formal._threshold_shape(replace(demand, claim=f"∀ x : Nat, {left} {op} {right}"))

    for cut in (*_EQUALITY_CUTS, "Nat.gcd 2 4", "2 ^ 1", "(fun n : Nat => n + 1) 1"):
        assert shape("Nat.succ (Nat.succ x)", cut) == shape("x", "0")
    assert shape("Nat.succ (Nat.succ x)", "1") == shape("Nat.succ x", "0")
    assert shape("Nat.succ x", "0") != shape("x", "0")
    assert shape("Nat.succ x", "Nat.min 2 0") != shape("x", "0")
    assert shape("x + 1", "0") != shape("x", "0")
    assert shape("Add.add x 1", "0") == shape("Nat.succ x", "0") == shape("Nat.add x 2", "1")
    assert shape("x + 0", "0") == shape("x", "0")
    assert shape("Nat.add (1 + 1) x", "2") == shape("x", "0")
    assert shape("Nat.add x 2", "1") != shape("x", "0")
    assert shape("Nat.succ (Nat.add x 2)", "2") == shape("Nat.add x 2", "1")
    assert shape("Nat.succ (Nat.add x 2)", "3") == shape("x", "0")
    assert shape("1 + (x + 2)", "3") == shape("x", "0")
    assert shape("x + x", "2") != shape("x", "0")
    assert shape("id (Nat.pred (Nat.succ (id x)))", "2") == shape("x", "2")


@pytest.mark.parametrize("op", ["=", "≠", "≤", "<", "≥", ">"])
def test_v2_truncated_subtraction_respects_closed_cut_and_operand_order(v2_planned_pairs, op):
    demand = v2_planned_pairs[0].target

    def shape(term, cut, reverse):
        left, right = (cut, term) if reverse else (term, cut)
        return formal._threshold_shape(replace(demand, claim=f"∀ x : Nat, {left} {op} {right}"))

    for reverse in (False, True):
        boundary = shape("Nat.pred x", "0", reverse)
        assert boundary != shape("x", "0", reverse)
        assert shape("(x - 1) + 1", "0", reverse) not in (boundary, shape("x", "0", reverse))
        assert shape("(x - 1) + 1", "1", reverse) == boundary
        assert shape("(x - 1) + 1", "2", reverse) == shape("x", "2", reverse)
        assert shape("((x - 1) + 2) - 1", "0", reverse) == shape("(x - 1) + 1", "0", reverse)
        for term in ("x - 1", "Nat.sub x 1", "Sub.sub x 1", "HSub.hSub x 1",
                     "0 + (x - 1)", "(x - 1) + (2 - 2)", "((x - 1) + 2) - 2",
                     "((x - 1) + 2) - 3", "Nat.pred ((x - 1) + 1)",
                     "Nat.sub (x + 1) 2", "Nat.pred (Nat.pred x)", "(x - 1) - 0", "(x - 1) - 1"):
            assert shape(term, "0", reverse) == boundary
            assert shape(term, "1", reverse) == shape("x", "2", reverse)


def test_v2_polymorphic_result_can_supply_more_binders(v2_kernel):
    signature = formal._constant_signature("id", _B_IMPORTS)
    binary = formal._constant_signature("Nat.add", _B_IMPORTS)
    args = (binary, "(Lean.Expr.const `Nat.add [])", "(Lean.Expr.bvar 0)", "(Lean.Expr.bvar 1)")
    assert formal._nat_positions(signature, args[:2]) == (set(), formal._PARTIAL_APPLICATION)
    assert formal._nat_positions(signature, args[:3]) == ({2}, formal._PARTIAL_APPLICATION)
    assert formal._nat_positions(signature, args) == ({2, 3}, True)


def test_v2_nat_candidate_guards_before_decimal_conversion():
    limit = 1 << 4096
    assert formal._nat_candidate(f"(nat_lit {'9' * 5000})") is None
    assert formal._nat_candidate(f"(nat_lit {limit + 1})") is None
    assert formal._nat_candidate(f"(nat_lit {limit})") == limit
    assert formal._nat_candidate(f"(Nat.succ (nat_lit {limit}))") is None
    assert formal._nat_candidate(f"(Nat.succ (nat_lit {limit - 1}))") == limit


def test_v2_growing_nat_calculations_respect_the_inclusive_bound():
    limit = 1 << 4096
    for op, exact, overflow in (
        ("ADD", (limit - 1, 1), (limit, 1)),
        ("MUL", (limit // 2, 2), (limit // 2, 4)),
        ("LCM", (limit, limit), (limit, 3)),
        ("POW", (2, 4096), (2, 4097)),
        ("SHL", (1, 4096), (1, 4097)),
    ):
        calculate = formal._NAT_CALCULATIONS[f"<NAT_{op}>"]
        assert calculate(*exact) == limit
        assert calculate(*overflow) is None


def test_v2_captured_nat_exact_bound_and_oversized_intermediates(v2_kernel):
    limit = 1 << 4096
    for cut in (*_NAT_OVERFLOW_CUTS, *_NAT_PRODUCT_CUTS):
        expr = _nat_operand(cut)
        assert formal._nat_candidate(formal._scalar_source(expr)) is None
        assert formal._canonical_partial(expr, _B_IMPORTS, nat_arg=True) == "<NAT_CONST>"
    for cut in _NAT_BOUNDARY_CUTS:
        expr = _nat_operand(cut)
        assert formal._canonical_partial(expr, _B_IMPORTS, nat_arg=True) == ("<NAT_VAL>", limit)
    below = _nat_operand("2 ^ 4096 - 1")
    assert formal._canonical_partial(below, _B_IMPORTS, nat_arg=True) == ("<NAT_VAL>", limit - 1)


def test_v2_captured_nat_values_require_kernel_confirmation(v2_kernel):
    # A nonstandard OfNat instance makes the obvious candidate wrong.
    custom = _nat_operand("@OfNat.ofNat Nat 23 ⟨5⟩")
    assert formal._nat_candidate(formal._scalar_source(custom)) == 23
    assert formal._eval_closed_nat(custom, _B_IMPORTS) == 5
    assert formal._eval_closed_nat(_nat_operand("List.length ([] : List Bool)"), _B_IMPORTS) == 0
    # These applications need a kernel search, including beyond 2^30.
    assert formal._eval_closed_nat(_nat_operand(_FUNCTION_TWO), _B_IMPORTS) == 2
    assert formal._eval_closed_nat(_nat_operand("Function.const Nat 2147483648 0"), _B_IMPORTS) == 1 << 31

    wrapped = _nat_operand("@id (Nat → Nat → Nat) Nat.add (nat_lit 1) (nat_lit 1)")
    assert formal._scalar_source(wrapped) == "(@_root_.Nat.add (nat_lit 1) (nat_lit 1))"
    assert formal._eval_closed_nat(wrapped, _B_IMPORTS) == 2
    hits = formal._verified_nat_value.cache_info().hits
    nested = _nat_operand("Nat.add (id (nat_lit 1)) (id (nat_lit 1))")
    assert formal._eval_closed_nat(nested, _B_IMPORTS) == 2
    assert formal._verified_nat_value.cache_info().hits == hits + 1


def test_v2_closed_scalar_sources_preserve_binders_levels_and_literals(v2_kernel):
    assert formal._eval_closed_nat(_nat_operand("List.length [Prop, Nat]"), _B_IMPORTS) == 2
    zero = "(Lean.Level.zero)"
    one = f"(Lean.Level.succ {zero})"
    two = f"(Lean.Level.succ {one})"
    assert formal._scalar_source(f"(Lean.Expr.sort (Lean.Level.max {two} {one}))") == "(Sort 2)"
    assert formal._scalar_source(f"(Lean.Expr.sort (Lean.Level.imax {two} {zero}))") == "Prop"
    assert formal._scalar_source(f"(Lean.Expr.sort (Lean.Level.imax {one} {two}))") == "(Sort 2)"
    quoted = r'"left ) \"right\""'
    assert formal._scalar_source(f"(Lean.Expr.lit (Lean.Literal.strVal {quoted}))") == quoted

    # The canonical worker normally unfolds let bindings and elaborates .2 as Prod.snd.
    pair = formal._expr_spine(formal.v2_canonical_batteries_claim("(1, 2) = (0, 0)", _B_IMPORTS))[-1][-2]
    proj = f"(Lean.Expr.proj `Prod 1 {pair})"
    binding = f"(Lean.Expr.letE `n (Lean.Expr.const `Nat []) {proj} (Lean.Expr.bvar 0) false)"
    assert formal._closed_expr(binding)
    assert formal._eval_closed_nat(binding, _B_IMPORTS) == 2
    assert not formal._closed_expr(binding.replace(proj, "(Lean.Expr.bvar 0)"))
    assert not formal._closed_expr(binding.replace("bvar 0", "bvar 1"))


def test_v2_nat_candidates_need_one_kernel_confirmation_each(v2_kernel, monkeypatch):
    calls = []
    check = formal._nat_test

    def observe(*args):
        calls.append(args)
        return check(*args)

    monkeypatch.setattr(formal, "_nat_test", observe)
    formal._verified_nat_value.cache_clear()
    expected = {"add": 10, "sub": 2, "mul": 24, "div": 1, "mod": 2, "pow": 1296,
                "max": 6, "min": 4, "gcd": 2, "lcm": 12, "shiftLeft": 96, "shiftRight": 0,
                "land": 4, "lor": 6, "xor": 2}
    assert set(formal._NAT_CALCULATIONS) == set(formal._NAT_DIRECT)
    cases = {f"Nat.{op} 6 4": value for op, value in expected.items()}
    cases.update(dict.fromkeys(_LARGE_NAT_CUTS, 1 << 31))
    for term, value in cases.items():
        expr = _nat_operand(term)
        calls.clear()
        assert formal._canonical_partial(expr, _B_IMPORTS, nat_arg=True) == ("<NAT_VAL>", value)
        assert calls == [("beq", formal._scalar_source(expr), str(value), _B_IMPORTS)]


@pytest.mark.parametrize("op", ["Nat.add", "Nat.ble"])
def test_v2_bare_partial_applications_strip_id_and_keep_numerals(v2_kernel, op):
    def partial(term):
        eq = formal.v2_canonical_batteries_claim(f"({term}) = {op} 0", _B_IMPORTS)
        left = formal._expr_spine(eq)[-1][-2]
        return formal._canonicalize_thresholds(left, imports=_B_IMPORTS)

    plain = partial(f"{op} 1")
    assert isinstance(plain, tuple)
    assert plain == partial(f"id ({op} 1)") == partial(f"id {op} 1") == partial(f"{op} (id 1)")
    two = partial(f"{op} 2")
    assert plain != two
    for cut in ("1 + 1", "Nat.succ (Nat.succ Nat.zero)", "id Nat.add 1 1",
                "id (id Nat.add 1) (id 1)", "Nat.add (id 1) (id 1)", "List.length [true, false]"):
        assert partial(f"{op} ({cut})") == two
    assert partial(f"id {op} (id Nat.add 1 1)") == partial(f"id ({op} (1 + 1))") == two
    if op == "Nat.add":
        assert two == ("<NAT_PARTIAL>", "<NAT_ADD>", ("<NAT_VAL>", 2))
        assert two == partial("@Add.add Nat _ (1 + 1)") == partial("@HAdd.hAdd Nat Nat Nat _ (1 + 1)")
        assert two != partial("Nat.mul 2")
        assert two != partial("@Add.add Nat ⟨Nat.mul⟩ 2")


def test_v2_partial_applications_preserve_captured_nat_arguments(v2_planned_pairs):
    demand = v2_planned_pairs[0].target

    def shape(claim):
        return formal._threshold_shape(replace(demand, claim=claim))

    for claim in ("∀ f : Nat → Nat → Nat, f {} = Nat.succ",
                  "∀ x : Nat, List.map (List.take {}) [[x]] = []",
                  "∀ x : Nat, List.map (Nat.add {}) [x] = []"):
        assert shape(claim.format(1)) != shape(claim.format(2))
        assert shape(claim.format(1)) == shape(claim.format("(id 1)"))
        assert shape(claim.format(2)) == shape(claim.format("(1 + 1)"))
    applied = "∀ (f : Nat → Nat → Nat) (x : Nat), f {} x = 0"
    assert shape(applied.format(1)) == shape(applied.format(2))


@pytest.mark.parametrize("operation", ["@Vector.get Nat", "@Fin.val"])
def test_v2_partial_applications_preserve_size_indices(v2_kernel, operation):
    def indexed(size):
        term = f"({operation} {size})"
        eq = formal.v2_canonical_batteries_claim(f"{term} = {term}", _B_IMPORTS)
        left = formal._expr_spine(eq)[-1][-2]
        return formal._canonicalize_thresholds(left, imports=_B_IMPORTS)

    assert indexed(2) != indexed(3)


def test_v2_nat_comparison_aliases_and_two_open_offsets(v2_planned_pairs):
    demand = v2_planned_pairs[0].target

    def shape(body):
        return formal._threshold_shape(replace(demand, claim=f"∀ x : Nat, {body}"))

    assert shape("x + 1 = 2") == shape("2 = Add.add x 1")
    assert shape("id (Nat.add 1) x = 2") == shape("id Nat.add x 1 = 2") == shape("x = 1")
    assert shape("x + 1 ≠ 2") == shape("2 ≠ Nat.succ x") != shape("2 = Nat.succ x")
    assert shape("Nat.le 2 (x + 1)") == shape("2 ≤ x + 1") == shape("x + 1 ≥ 2")
    assert shape("Nat.lt 2 (x + 1)") == shape("2 < x + 1") == shape("x + 1 > 2")
    assert shape("0 < Nat.succ x") != shape("0 ≤ Nat.succ x")
    assert shape("Nat.beq x 1 = true") == shape("Nat.beq 2 (x + 1) = true")
    for op in ("ble", "blt"):
        assert shape(f"Nat.{op} x 1 = true") != shape(f"Nat.{op} 1 x = true")
        assert shape(f"Nat.{op} x 0 = true") != shape(f"Nat.{op} (x + 1) 0 = true")
    for op in ("=", "≠", "≤", "<", "≥", ">"):
        plain = shape(f"x {op} x * x")
        assert shape(f"Nat.succ (x + 1) {op} Add.add (x * x) (1 + 1)") == plain
        left = shape(f"Nat.succ x {op} x * x")
        right = shape(f"x {op} Nat.succ (x * x)")
        assert shape(f"2 + x {op} x * x + 1") == left
        assert shape(f"x + 1 {op} Nat.add (x * x) 2") == right
        assert len({plain, left, right}) == 3


def test_v2_nat_sums_collect_both_branches_before_cancellation(v2_planned_pairs):
    demand = v2_planned_pairs[0].target

    def shape(body):
        return formal._threshold_shape(replace(demand, claim=f"∀ x y : Nat, {body}"))

    plain = shape("x + y = 0")
    shifted = shape("(x + y) + 1 = 0")
    assert shifted == shape("y + (1 + x) = 0") != plain
    assert shape("(x + 2) + (1 + y) = 2") == shifted
    assert shape("(x + 2) + (1 + y) = 3") == plain
    assert shape("Nat.pred (Add.add y (1 + x)) = 0") == plain
    assert shape("Nat.sub ((x + 2) + (1 + y)) 3 = 0") == plain
    assert shape("Sub.sub ((x + 2) + (1 + y)) 2 = 0") == shifted
    assert shape("(x + 2) + (1 + y) ≤ (y + 3) + y") == shape("x + y ≤ y + y")
    assert shape("(x + 2) + (1 + y) ≤ y + 2") == shape("Nat.succ (x + y) ≤ y")
    assert shape("x + x + y = 0") == shape("x + (y + x) = 0") != plain
    assert shape("(x + 1) - 2 = 0") != shape("x = 0")
    assert shape("(x + 1) - y = 0") != shape("x = 0")


def test_v2_opaque_nat_cut_keeps_unproved_offsets(v2_planned_pairs):
    def shape(body):
        return formal._threshold_shape(replace(v2_planned_pairs[0].target, claim=f"∀ x : Nat, {body}"))

    opaque = "Classical.choice (inferInstance : Nonempty Nat)"
    for term in (opaque, "2 ^ 100000", "1 <<< 100000"):
        assert formal._canonical_partial(_nat_operand(term), _B_IMPORTS, nat_arg=True) == "<NAT_CONST>"
    for shift, cut in (("1", opaque), (opaque, "0")):
        assert formal._cancel_offsets("base", [shift], cut, _B_IMPORTS) == ("<NAT_ADD>", "base", (shift,))

    functions = "List.length [fun x : Nat => x, fun x : Nat => x + 1]"
    captured = "List.map (Nat.add ({})) [x] = []"
    assert shape(captured.format(functions)) == shape(captured.format("2"))
    assert len({shape(captured.format(term)) for term in (opaque, "0", "2")}) == 3
    for comparison in ("x + 1 ≤ {}", "{} ≤ x + 1"):
        assert shape(comparison.format(functions)) == shape(comparison.format("2"))
        unresolved = shape(comparison.format(opaque))
        assert len({unresolved, shape(comparison.format("0")), shape(comparison.format("2"))}) == 3


def test_v2_nat_offsets_under_functions_and_full_binary_operators(v2_planned_pairs):
    demand = v2_planned_pairs[0].target

    def shape(term):
        return formal._threshold_shape(replace(demand, claim=f"∀ (f : Nat → Nat) (x : Nat), f ({term}) = 2"))

    for shift in ("x + 1", "1 + x", "Add.add x 1", "Nat.add x 1", "Nat.succ (x + 0)"):
        assert shape(shift) == shape("Nat.succ x") != shape("x")
    assert shape("x + 0") == shape("0 + x") == shape("x")
    assert shape("Nat.pred (Add.add x 0)") == shape("Nat.pred x") != shape("x")
    assert shape("x - 0") == shape("Nat.sub (x + 0) 0") == shape("x")
    assert shape("Nat.pred (Nat.pred x)") == shape("(x - 1) - 1") == shape("Nat.sub (x + 1) 3")
    assert shape("Nat.succ (x - 1)") == shape("1 + Nat.pred x") != shape("x")
    assert shape("(x - 1) + x") == shape("x + Nat.pred x") != shape("(x + x) - 1")
    assert shape("(x + 0) - 2") == shape("x - 2") != shape("x")
    assert shape("Nat.pred (Add.add x 1)") == shape("Nat.sub (x + 2) 2") == shape("x")
    assert shape("(x + 2) - 1") == shape("Nat.pred (x + 2)") == shape("x + 1")
    assert shape("x + (1 + x)") == shape("Nat.succ (x + x)") != shape("x + x")
    assert shape("(x + x * x) + x") == shape("x + (x + x * x)")
    heads = set()
    for direct, homogeneous, op in (
        ("Nat.add", "Add.add", "+"), ("Nat.sub", "Sub.sub", "-"), ("Nat.mul", "Mul.mul", "*"),
        ("Nat.div", "Div.div", "/"), ("Nat.mod", "Mod.mod", "%"), ("Nat.pow", "Pow.pow", "^"),
        ("Nat.shiftLeft", "ShiftLeft.shiftLeft", "<<<"), ("Nat.shiftRight", "ShiftRight.shiftRight", ">>>"),
        ("Nat.land", "AndOp.and", "&&&"), ("Nat.lor", "OrOp.or", "|||"), ("Nat.xor", "XorOp.xor", "^^^"),
    ):
        expected = shape(f"x {op} x")
        assert shape(f"{direct} x x") == shape(f"{homogeneous} x x") == expected
        assert expected not in heads
        heads.add(expected)


@pytest.mark.parametrize(("carrier", "term"), [("Vector Nat", "v.get 1"), ("Fin", "v.val")])
def test_v2_successor_cancellation_preserves_indexed_carriers(v2_planned_pairs, carrier, term):
    demand = v2_planned_pairs[0].target

    def shape(size, body):
        return formal._threshold_shape(replace(demand, claim=f"∀ v : {carrier} {size}, {body}"))

    for wrapped in (f"Nat.succ ({term}) = Nat.max 1 2", f"{term} + 1 = 2"):
        assert shape(2, wrapped) == shape(2, f"{term} = 1")
        assert shape(2, wrapped) != shape(3, wrapped)


def test_v2_nat_positions_without_signature_reflection(v2_planned_pairs, monkeypatch):
    demand = v2_planned_pairs[0].target
    monkeypatch.setattr(formal, "_constant_signature", lambda *_: None)

    def shape(term):
        return formal._threshold_shape(replace(demand, claim=f"∀ x : Nat, {term}"))

    for op in ("=", "≠", "≤", "<", "≥", ">"):
        assert shape(f"Nat.succ x {op} List.length [true, false]") == shape(f"Nat.succ x {op} 2")
    for term in ("x + {}", "x <<< {}", "Nat.gcd x {}", "max x {}", "min x {}",
                 "if x = 3 then {} else x", "Nat.ble x {}"):
        literal = term.format("2")
        closed = term.format("(List.length [true, false])")
        assert shape(f"({literal}) = ({literal})") == shape(f"({closed}) = ({literal})")
    assert shape("Nat.add 1 = Nat.add x") != shape("Nat.mul 1 = Nat.add x")
    for op in ("ble", "blt", "beq"):
        assert shape(f"List.map (Nat.{op} 1) [x] = []") != shape(f"List.map (Nat.{op} 2) [x] = []")


def test_v2_arithmetic_thresholds_preserve_indices_and_open_terms(v2_planned_pairs):
    a = v2_planned_pairs[0].source

    def shape(domain, expr):
        return formal._threshold_shape(replace(a, claim=f"∀ x : {domain}, x = x ∧ 0 ≤ ({expr})"))

    for domain in ("Vector Nat", "Fin"):
        assert shape(domain + " 2", "2") != shape(domain + " 3", "2")
        assert shape(domain + " (1 + 1)", "2") != shape(domain + " (1 + 2)", "2")
    for cut in ("Nat.pred 3", "(nat_lit 2)", "Nat.add 1 2", "Nat.sub 4 2", "Nat.mul 2 3",
                "Nat.div 5 2", "Nat.mod 5 2", "Nat.pow 2 3", "(4 - 1) * 2", "(4 / 2) % 3", "2 ^ 3",
                "Nat.max 1 2", "Nat.min 2 3", "1 + (id 1)", "1 <<< 1", "Nat.gcd 4 6",
                "(fun z : Nat => z + 1) 1", "List.length [true, false]"):
        assert shape("Nat", cut) == shape("Nat", "2")
        assert shape("Nat", f"x + ({cut})") == shape("Nat", "x + 2")
    assert shape("Nat", "x + 1") != shape("Nat", "2")
    assert shape("Nat", "(fun z : Nat => z + x) 1") != shape("Nat", "2")
    assert shape("Nat", "(fun z : Nat => z + x) (Nat.max 1 2)") == shape("Nat", "(fun z : Nat => z + x) 2")
    assert shape("Nat → Nat", "x (List.length [true, false])") == shape("Nat → Nat", "x 2")
    for nested in ("(List.replicate {} x).length", "if x = 4 then {} else 0",
                   "List.getD [x] {} x", "Nat.gcd x {}", "x <<< {}", "x &&& {}"):
        literal = shape("Nat", nested.format("2"))
        for cut in ("(List.length [true, false])", "((fun n : Nat => n) 2)"):
            assert shape("Nat", nested.format(cut)) == literal

    def non_scalar(value):
        return formal._threshold_shape(replace(a, claim=f"∀ x : Bool, x = true ∧ {value}"))

    assert non_scalar("x = false") != non_scalar("x = true")
    assert non_scalar("([] : List Nat) = []") != non_scalar("([] : List Nat) = [0]")
    assert non_scalar("some (Nat.max 1 2) = none") == non_scalar("some 2 = none")
    assert non_scalar("some (Nat.gcd 4 6) = none") == non_scalar("some 2 = none")
    assert non_scalar("some (List.length [true, false]) = none") == non_scalar("some 2 = none")
    assert non_scalar("some true = none") != non_scalar("some false = none")
    assert non_scalar("(@id Nat) = Nat.succ") != non_scalar("(@id Nat) = Nat.pred")


def test_v2_inspected_nat_cuts_authenticate_after_reservation_and_share_one_credit(
        tmp_path, monkeypatch, v2_kernel):
    cuts = {"literalTwo": "2", "maxTwo": "Nat.max 1 2", "minTwo": "Nat.min 2 3",
            "idTwo": "1 + (id 1)", "shiftTwo": "1 <<< 1",
            "addTwo": "Nat.add 1 1", "powTwo": "Nat.pow 2 1"}
    declarations = ["theorem boundedSource (x : Nat) (h : x ≤ 4) : x ≤ 4 := h"]
    for name, cut in cuts.items():
        prop = f"x ≤ 4 ∧ x ≤ ({cut})"
        declarations.append(f"theorem {name} (x : Nat) (h : {prop}) : {prop} := h")
    goals = _inspect_synthetic_declarations("\n".join(declarations))
    for name in ("addTwo", "powTwo"):
        assert "[mdata borrowed:1 Nat]" in goals[name].type_text
    add = goals["addTwo"]
    substituted = goals["powTwo"].expr
    forged_digest = formal.digest((add.module, add.name, add.receipt, add.digest, substituted))
    assert not formal._authenticated(replace(add, expr=substituted, ast_digest=forged_digest), v2_kernel)
    arena = dict(base_bundles=[], unmodified=[
        dict(group=g.module, client=g.name, id=g.name, split="D1", stream_kind="unmodified",
             challenge_receipt=g.receipt) for g in goals.values()])
    manifest, kwargs = _release(tmp_path, monkeypatch)
    manifest["arena_a"] = dict(selected=[])

    def prepare(run):
        assert run.phase == "PLANNING" and _slot(kwargs).is_file()
        inventory = tuple(d for d in formal.formal_inventory(
            arena, {(g.module, g.name): g for g in goals.values()}, v2_kernel)
            if d.trace.rule == "DROP_HYP")
        pairs = formal.plan_v2_formal_pairs(inventory, v2_kernel)
        assert {p.target.origin.client for p in pairs if p.rule == "CONJ_PROJ_LEFT"} == set(cuts)
        return nullcontext((census._Plan((), (), ()), census._Plan(inventory, pairs, ()), v2_kernel))

    monkeypatch.setattr(census, "_prepare_plans", prepare)
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["b_status"] == "COMPLETED", _events(kwargs)[-1]
    totals = result["arena_b"]
    assert totals["verified_incidences"] == len(cuts)
    assert totals["opportunities_total"] == 1
    assert totals["secondary_ladder_variants"] == len(cuts) - 1


@pytest.mark.parametrize(("original", "substituted"), [("vectorThree", "vectorTwo"), ("eqFour", "leFour")])
def test_v2_recomputed_ast_digest_cannot_override_type_text(
        v2_kernel, v2_synthetic_asts, round2_asts, original, substituted):
    goals = v2_synthetic_asts | round2_asts
    t, other = goals[original], goals[substituted]
    assert formal.digest(t.type_text) == t.digest
    forged_digest = formal.digest((t.module, t.name, t.receipt, t.digest, other.expr))
    forged = replace(t, expr=other.expr, ast_digest=forged_digest)
    derived = next(d for d in _formal_demands(other, v2_kernel) if d.trace.rule == "DROP_HYP")
    trace = replace(derived.trace, original_decl=t.name, original_type_digest=t.digest,
                    ast_digest=forged_digest, steps=(forged_digest, derived.trace.steps[1]))
    for validator in (formal.validate_client_demand, formal.validate_semantic_fidelity):
        for session in (None, v2_kernel):
            assert validator(other, derived.trace, derived.claim, session)
            assert not validator(forged, trace, derived.claim, session)
            assert not validator(replace(forged, type_text=other.type_text), trace, derived.claim, session)
    with pytest.raises(ValueError, match="provenance"):
        _formal_demands(forged, v2_kernel)


@pytest.mark.parametrize("name", ["idRfl", "addRfl"])
def test_v2_definitional_identity_cannot_authorize_transition(v2_kernel, round2_asts, name):
    t = round2_asts[name]
    candidate = formal._reserved_candidate(t)
    assert candidate is None
    item = dict(group=t.module, client=t.name, id=name, split="Eval", stream_kind="reserved",
                challenge_receipt=t.receipt)
    assert not formal.formal_transitions({"transition_clients": [item]}, {(t.module, t.name): t}, v2_kernel)
    assert not formal.verify_v2_formal_transition(
        candidate, _B_IMPORTS, v2_kernel, source_theorem=t)["verified"]


@pytest.mark.parametrize("name", ["poly", "withClass", "localTerm", "sortTerm"])
def test_v2_polymorphic_type_text_replay(v2_kernel, round2_asts, name):
    t = round2_asts[name]
    demand = next(d for d in _formal_demands(t, v2_kernel) if d.trace.rule == "DROP_HYP")
    assert formal.validate_client_demand(t, demand.trace, demand.claim)
    assert formal.validate_semantic_fidelity(t, demand.trace, demand.claim, v2_kernel)
