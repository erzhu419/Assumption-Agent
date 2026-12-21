"""Synthetic K0 v2.0 acceptance tests. No admitted demand or production reservation."""

import json
import multiprocessing
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from hegel_dual.core.schema import (
    ClaimRecord, ContextRecord, CoreState, EvidenceRecord, EvidenceStatus, VerifierReceipt,
)
from hegel_dual.stage0 import CostPlan
from hegel_dual.stage0 import arena_a_v2_models as models
from hegel_dual.stage0 import arena_b_v2_formal as formal
from hegel_dual.stage0 import k0_3_census as inspector
from hegel_dual.stage0 import k0_v2_census as census
from hegel_dual.stage0 import k0_v2_manifest as v2_manifest
from hegel_dual.stage0 import structural_maps as formal_maps
from hegel_dual.stage0.authority import CoherentFinitePopulationDesign
from hegel_dual.stage0.k0_admission import ParsedRow, _table_hash


def _model_claim(family="CONVEX", **overrides):
    population = models.PopulationScope("D1", "unmodified", models.K0_C0_WITNESS_VIEW,
                                        frozenset({"c1"}), (), "CLIENT_LOCAL")
    value = Fraction(1) if family in {"PIECEWISE_HINGE", "BOUNDED_SLOPE_AFFINE", "LIPSCHITZ"} else None
    claim = models.ModelClassClaim("synthetic", population, "x", "V", "y", "A", "t", (0, 2),
                                   family, value, Fraction(1, 4), "Quarter-ampere band")
    return replace(claim, **overrides)


def _model_rows(ys=(0, 1, 0), client="c1"):
    return tuple(models.ExactRecord(f"r{i}", client, Fraction(i), Fraction(y))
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
    assert receipt.dependencies == (("exact", state.evidence[0].version),)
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
    rows = (*_model_rows([0]*301), models.ExactRecord("last", "c1", 300, 1))
    cert = models.find_farkas_certificate(claim, rows)
    assert cert.certificate_kind == "REPEATED_X"
    assert cert.row_ids == ("r300", "last")
    assert cert == models.find_farkas_certificate(claim, reversed(rows), max_records_cap=2)
    assert models.verify_farkas_certificate(claim, cert, {r.row_id: r for r in rows})["verified"]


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
    mixed = (models.ExactRecord("a", "c1", 0, 1), models.ExactRecord("b", "c2", 0, 2))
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


def _abstract_allocations():
    rows, sources, bundles = [], {}, []
    for j in range(1, 21):
        rank = str(j) if j < 20 else "R1"
        split = ("Eval", "D1", "D2")[j % 3]
        bundles.append(dict(group=rank, client="c", j=j, id=f"s{j}", stratum="S-", split=split))
        sources[rank] = dict(bundles={"c": split}, table_sha256=sha256(rank.encode()).hexdigest())
        rows.extend((rank, split, "unit", k) for k in range(400 if rank in {"6", "7", "R1"} else 120))
    return dict(sources=sources, base_bundles=bundles), rows


def test_view_partition_is_exact_order_independent_and_rejects_row_aliases():
    panel = v2_manifest
    rows = [("rank", split, "u", i + offset * 30)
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
        panel.partition_evidence_views([*rows, ("rank", "D2", "other", 1)])


def test_paid_plan_binds_all_allocations_after_partition_and_replays_tape():
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    audit = panel.compute_v2_power_plan(CostPlan(51, 1, 2), arena_a=arena, rows=rows)
    assert audit["verdict"] == "PASS" and audit["n"] == 25
    assert audit == panel.compute_v2_power_plan(arena_a=arena, rows=reversed(rows))
    paid = audit["paid_action_schedule"]
    assert paid["zero_spare_capacity"] and paid["free_fits"] == paid["free_checks"] == paid["free_recovery_probes"] == 0
    assert "initialization" in paid["fixed_unit"] and "registration" in paid["fixed_unit"]
    assert [c["j"] for c in audit["cases"]] == list(range(1, 21))
    used = set()
    for case in audit["cases"]:
        assert case["eligible_blocks_available"] >= 25 and case["N_eligible"] == 20
        assert case["population_scope"]["view"] == panel.CONFIRMATION_STAT_VIEW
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
        replay = CoherentFinitePopulationDesign(
            raw_blocks=finite["raw_blocks"], predictor_digest=case["predictor_digest"],
            rng_tape=finite["rng_tape"], null_p=Fraction(case["p_j"]),
            committed_losses={key: Fraction(loss) for key, loss in finite["committed_losses"].items()})
        assert list(replay.reveal_order) == finite["reveal_order"]
        assert replay.N_eligible == 20 and set(replay.eligible_blocks) <= set(case["block_ids"])
    assert Fraction(audit["cases"][-1]["checks"]["stochastic"]["power"]) > Fraction(91, 100)


@pytest.mark.parametrize(("budget", "multiplicity"), [(49, 1), (51, 2)])
def test_insufficient_power_for_short_horizon_or_extra_test(budget, multiplicity):
    arena, rows = _abstract_allocations()
    audit = v2_manifest.compute_v2_power_plan(CostPlan(budget, 1, 2), arena_a=arena,
                                              rows=rows, m_j=multiplicity)
    last = audit["cases"][-1]
    assert audit["verdict"] == last["status"] == "HOLD"
    assert last["checks"]["stochastic"]["n"] == (budget - 1) // 2
    assert Fraction(last["checks"]["stochastic"]["power"]) < Fraction(9, 10)


@pytest.mark.parametrize("shortfall", [0, 19, 24])
def test_single_confirmation_shortage_forces_hold_without_reallocation(shortfall):
    arena, rows = _abstract_allocations()
    panel = v2_manifest
    witnesses = [r for r in rows if r[0] == "1" and panel.row_view(r) == panel.K0_C0_WITNESS_VIEW]
    available = [r for r in rows if r[0] == "1" and panel.row_view(r) == panel.CONFIRMATION_STAT_VIEW]
    retained = witnesses + available[:shortfall] + [r for r in rows if r[0] != "1"]
    audit = panel.compute_v2_power_plan(arena_a=arena, rows=retained)
    assert audit["verdict"] == audit["cases"][0]["status"] == "HOLD"
    assert audit["cases"][0]["eligible_blocks_available"] == shortfall
    assert all(c["status"] == "PASS" for c in audit["cases"][1:])


def test_release_authorization_is_exact_unambiguous_and_sequential(tmp_path):
    panel = v2_manifest
    auth = panel.ReleaseAuthorization("v2.0", "e"*40, "f"*64, "a"*64, 0, 0, 0, True, True)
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
    ):
        path.write_text(json.dumps({**record, name: wrong}))
        assert not allowed()
    for wire in ("{", "{}", "[]", '{"tier1_p0":1,' + json.dumps(record)[1:]):
        path.write_text(wire)
        assert not allowed()


def test_v2_manifest_carries_exact_assignments_and_rejects_rehashed_changes(tmp_path, monkeypatch):
    panel, prior = v2_manifest, v2_manifest.prior
    labels = {f"{s}-{i}": s for s in ("D1", "D2", "Eval") for i in range(8)}
    ranks, modules = [f"P{i}" for i in range(8)], [f"F{i}" for i in range(5)]
    closure = {f"hegel_dual/stage0/{name}.py": "c"*64
               for name in ("arena_a_parsers", "k0_admission", "run_k0_2_arena_a")}
    a = dict(sources={rank: dict(bundles=labels, table_sha256="b"*64) for rank in ranks},
             parser_sha256="c"*64, admission_sha256="c"*64, runner_sha256="c"*64,
             selected=ranks, folds=ranks[::-1])
    archive = tmp_path / "synthetic.zip"
    with ZipFile(archive, "w") as release:
        release.writestr("Synthetic.lean", "import Init")
    b = dict(archive=archive.name, archive_sha256=sha256(archive.read_bytes()).hexdigest(),
             selected=modules, folds=modules[::-1], details=[
                 dict(module=m, bundles=list(labels.items()),
                      challenge_receipts=[(c, f"proof-{m}-{c}") for c in labels]) for m in modules])
    expected_a, expected_b = deepcopy((a, b))
    prior._assign("A", expected_a)
    prior._assign("B", expected_b)
    monkeypatch.setattr(prior, "_git_snapshot", lambda clean: ("f"*40, closure))
    monkeypatch.setattr(panel, "INPUT_ROOT", tmp_path)
    monkeypatch.setattr(prior, "_screenings", lambda path: deepcopy((a, b)))
    monkeypatch.setattr(panel, "_exposed_m0_targets", lambda: [f"target{i}" for i in range(40)])
    pins = {}
    original_pin = prior._pinned

    def synthetic_pin(path, digest):
        pins[path.name] = digest
        if path.name == archive.name:
            return original_pin(archive, digest)
        return b"synthetic protocol"

    monkeypatch.setattr(prior, "_pinned", synthetic_pin)
    rows = [(rank, s, "unit", i + offset * 120) for rank in ranks
            for offset, s in enumerate(("D1", "D2", "Eval")) for i in range(120)]
    monkeypatch.setattr(census, "_row_identities", lambda root, arena: iter(rows))
    output = tmp_path / "frozen"
    frozen = panel.freeze_v2_panel_manifest(output)
    assert pins["HEGEL_DUAL_STAGE0_K0_V2_0.md"] == panel.SPEC_SHA256
    assert frozen["inputs_sha256"] == prior._INPUTS
    assert frozen["one_shot_lock"] == panel.LOCK_FILE and frozen["protocol_version"] == "v2.0"
    for arena, expected in (("arena_a", expected_a), ("arena_b", expected_b)):
        for field in ("base_bundles", "unmodified", "transition_clients", "outer_folds",
                      "impossible_twins", "resolvable_twins"):
            assert frozen[arena][field] == expected[field]
    assert frozen == panel.verify_v2_panel_manifest(output)
    with pytest.raises(FileExistsError):
        panel.freeze_v2_panel_manifest(output)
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


def _gate(pass_gate):
    return _ledger([_incidence(str(i % 3), i, stream="unmodified" if i < 2 else "intervened")
                    for i in range(10 if pass_gate else 9)])[1]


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
    release = v2_manifest.ReleaseAuthorization("v2.0", "f"*40, digest, "c"*64, 0, 0, 0, True, True)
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
        return _gate(a), {"counts_toward_k0_minima": False}

    def second(run, plan, session):
        calls.append("B")
        return _gate(b)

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

    monkeypatch.setattr(census, "_evaluate_a", abort if which == "A" else lambda *_: (_gate(True), {}))
    monkeypatch.setattr(census, "_evaluate_b", abort)
    report = census.run_v2_one_shot_census(**kwargs)
    assert report["verdict"] == "HOLD" and report["reason"] == "CENSUS_ABORTED"
    assert report["a_status"] == ("UNSCORED" if which == "A" else "COMPLETED")
    assert report["b_status"] == "UNSCORED" and "arena_b" not in report
    assert "unreleased" not in json.dumps(report)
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
    assert not kwargs["custody_dir"].exists() and not list(kwargs["root"].iterdir())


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
    monkeypatch.setattr(census, "_evaluate_a", lambda *_: (_gate(True), {}))
    monkeypatch.setattr(census, "_evaluate_b", lambda *_: _gate(True))
    exclusive = inspector._exclusive

    def simultaneous(directory, name):
        if name == census.LOCK_FILE:
            barrier.wait(timeout=10)
        return exclusive(directory, name)

    def attempt():
        queue.put(census.run_v2_one_shot_census(**kwargs))

    monkeypatch.setattr(inspector, "_exclusive", simultaneous)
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
    with formal_maps.batteries_session(archive) as session:
        yield session


@pytest.fixture(scope="module")
def v2_synthetic_asts(v2_kernel):
    # Typecheck in a fresh synthetic module under bwrap. The inspector
    # transmits no proof values to the planner or to the proper-import worker.
    decls = """
theorem boolGoal (x : Bool) (h : x = true) : x = true := h
theorem iffGoal (x : Nat) : x = 0 ↔ x = 0 := Iff.rfl
theorem equal (x : Nat) (h : x = 3) : x = 3 := h
theorem lower (x : Nat) (h : x ≤ 3) : x ≤ 3 := h
theorem guarded (x : Nat) (h : x = 3) (_ : x < 5) : x = 3 := h
theorem leftPair (x : Nat) (h : x = 3 ∧ x ≤ 4) : x = 3 ∧ x ≤ 4 := h
theorem rightPair (x : Nat) (h : 0 ≤ x ∧ x = 3) : 0 ≤ x ∧ x = 3 := h
theorem wrapped (x : Nat) (h : x = 3) : Nat.pred x = Nat.pred 3 := congrArg Nat.pred h
theorem allEqual (x y : Nat) (h : x = y) : x = y := h
theorem atZero (x : Nat) (h : x = 0) : x = 0 := h
theorem atIndex (v : Vector Nat 2) (h : v.get 1 = 1) : v.get 1 = 1 := h
theorem asList (v : Vector Nat 2) (h : v.toList = [0,1]) : v.toList = [0,1] := h
theorem permGoal (x y : List Nat) (h : x.Perm y) : x.Perm y := h
theorem finGoal (x : Fin 3) (h : x = 1) : x = 1 := h
"""
    build = ("cat > Example.lean <<'LEAN'\n" + decls + "\nLEAN\n"
             "lean -j1 -o Example.olean Example.lean >&2\nlean -j1 --stdin\n")
    names = [line.split()[1] for line in decls.splitlines() if line.startswith("theorem ")]
    script = inspector._INSPECTOR + f"\n#eval inspect `Example {json.dumps(names)}\n"
    lean = formal_maps.lean
    rows = lean._run(("/bin/sh", "-ec", build), script, mounts=lean._TOOLS, timeout=40).require()
    return {name: inspector._Theorem(name, _B_MODULE, "test", sha256(typ.encode()).hexdigest(), expr)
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
    ("GUARD_DROP", "∀ (x : Nat), x = x → x = 3", "∀ (x : Nat), x = 3", "fun hB x _ => hB x"),
    ("CONJ_PROJ_LEFT", "1 = 3", "1 = 3 ∧ True", "fun hB => And.left hB"),
    ("CONJ_PROJ_RIGHT", "1 = 3", "1 = 3 ∧ 1 = 3", "fun hB => And.right hB"),
    ("EQ_TO_LE", "∀ (x : Nat), x ≤ x", "∀ (x : Nat), x = x", "fun hB x => Nat.le_of_eq (hB x)"),
    ("CONGR_ARG", "∀ (x : Nat), Nat.succ x = Nat.succ 3", "∀ (x : Nat), x = 3",
     "fun hB x => congrArg Nat.succ (hB x)"),
    ("CONGR_ARG", "∀ (x : Nat), x = 3", "∀ (x : Nat), x = 3",
     "fun hB x => congrArg (fun y => y) (hB x)"),
])
def test_v2_reversible_or_vacuous_schema_rejected(v2_kernel, kind, src, tgt, proof):
    mapping = formal_maps.BatteriesPositiveMap(_B_IMPORTS, src, tgt, proof, kind)
    assert not formal.verify_structural_properness(mapping, v2_kernel)[0]


def test_v2_receipt_binds_both_origins_and_liveness(v2_planned_pairs, v2_kernel):
    pair = next(p for p in v2_planned_pairs if p.rule == "EQ_TO_LE")
    context = formal.formal_context(pair, "manifest")
    for proof in formal.formal_counterexamples(pair.source):
        denial = formal_maps.batteries_source_refutation(
            pair.mapping.imports, pair.source.claim, proof, context, v2_kernel.archive)
        if denial:
            break
    assert denial
    state = inspector._state(pair.source.claim, pair.target.claim, denial)

    def replay(p=pair, s=state):
        return formal.v2_formal_target_exclusion(p, s, denial.receipt_id, proof, v2_kernel, "manifest")

    receipt = replay()
    assert receipt and receipt.verified and receipt.neg_rechecked
    assert receipt.dependencies == ((denial.receipt_id, state.evidence[0].version),)
    assert replay(s=replace(state, revoked=(denial.receipt_id,))) is None
    for end in ("source", "target"):
        demand = getattr(pair, end)
        altered = replace(demand, origin=replace(demand.origin, bundle_id="different"))
        assert replay(replace(pair, **{end: altered})) is None


@pytest.mark.parametrize("name", ["equal", "finGoal", "permGoal"])
def test_v2_nonsingleton_transition_proves_four_obligations(v2_synthetic_asts, v2_kernel, name):
    candidate = formal._reserved_candidate(v2_synthetic_asts[name])
    result = formal.verify_v2_formal_transition(candidate, _B_IMPORTS, v2_kernel)
    assert result["obligations"] == dict.fromkeys(("O1", "O2", "O3", "O4"), True)
    assert result["verified"] and result["allowed_axioms"] == []
    forged = replace(candidate, guard_witness_prop="True", guard_witness_proof="True.intro")
    assert not formal.verify_v2_formal_transition(forged, _B_IMPORTS, v2_kernel)["verified"]


def test_v2_equality_guard_control_fails_anti_congruence(v2_kernel):
    c = formal.FormalTransitionCandidate(
        _B_MODULE, "∀ (x y : Nat), Nat.succ x = Nat.succ y",
        "∀ (x y : Nat), x = y → Nat.succ x = Nat.succ y",
        "∃ (x y : Nat), x = y", "fun h x y _ => h x y",
        "fun h => (by decide : (1 : Nat) ≠ 2) (h 0 1)", "fun x y h => congrArg Nat.succ h",
        "⟨0, 0, rfl⟩", True)
    result = formal.verify_v2_formal_transition(c, _B_IMPORTS, v2_kernel)
    assert not result["verified"] and not result["obligations"]["O4"]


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


def test_v2_binary_transition_guard_witness_is_bound(v2_kernel):
    candidate = formal.FormalTransitionCandidate(
        _B_MODULE, "∀ (x y : Nat), x ≤ y", "∀ (x y : Nat), x < y → x ≤ y",
        "∃ (x y : Nat), x < y ∧ x ≠ y", "fun h x y _ => h x y",
        "fun h => (by decide : ¬ (1 ≤ (0 : Nat))) (h 1 0)", "fun x y h => Nat.le_of_lt h",
        "⟨0, 1, by decide, by decide⟩", True)
    result = formal.verify_v2_formal_transition(candidate, _B_IMPORTS, v2_kernel)
    assert result["verified"], result
    swapped = replace(candidate, guard_witness_prop="∃ (x y : Nat), y < x ∧ x ≠ y",
                      guard_witness_proof="⟨1, 0, by decide, by decide⟩")
    assert not formal.verify_v2_formal_transition(swapped, _B_IMPORTS, v2_kernel)["verified"]


def test_v2_order_conversion_rejects_definitionally_equal_nat_terms(v2_kernel):
    mapping = formal_maps.BatteriesPositiveMap(
        _B_IMPORTS, "∀ (x : Nat), x + 0 ≤ x", "∀ (x : Nat), x + 0 = x",
        "fun hB x => Nat.le_of_eq (hB x)", "EQ_TO_LE")
    assert not formal.verify_structural_properness(mapping, v2_kernel)[0]


def test_v2_formal_ladder_collapses_only_direct_cuts(v2_planned_pairs):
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
                # Responses outside the declared diagnostic envelopes make
                # both exact denials and separate control breaches observable.
                fields = {**conditions, spec.covariate: "1", spec.response: str((i % 2)*2000000)}
                rows.append(ParsedRow(fields, client, str(i), False))
        for x in (0, spec.transition_knot, 2*spec.transition_knot):
            # The sentinel will fail if the transition reads a target.
            fields = {spec.covariate: str(x), spec.response: "unavailable to the transition"}
            rows.append(ParsedRow(fields, "reserved", "design", False))
        arena["transition_clients"].append(dict(client="reserved", group=rank, split="Eval",
                                                 stream_kind="reserved", id=rank + "-reserved"))
        arena["sources"][rank] = dict(
            bundles={"c1": "D1", "c2": "D1", "reserved": "Eval"}, assets=[],
            splits={"D1": {"rows": 64}, "Eval": {"rows": 3}}, rows=len(rows),
            table_sha256=_table_hash(rows), raw_set_sha256=sha256(rank.encode()).hexdigest())
        measurements[rank] = rows
    return arena, measurements


def test_dual_evaluation_replays_both_receipt_types_and_isolates_diagnostics(
        tmp_path, monkeypatch, v2_planned_pairs, v2_kernel, v2_synthetic_asts):
    manifest, kwargs = _release(tmp_path, monkeypatch)
    a, measurements = _synthetic_measurements(("8", "3", "5"))
    manifest["arena_a"] = a
    monkeypatch.setattr(v2_manifest, "INPUT_ROOT", tmp_path)
    monkeypatch.setattr(census, "parse_arena_a", lambda rank, _: {"measurements": measurements[rank]})
    strata = {}
    for rank in a["selected"]:
        for client, condition in census._screened(tmp_path, a, rank, "strata"):
            strata.setdefault((rank, client), set()).add(condition)
    physical = census._physical_plan(a, strata)
    pairs = v2_planned_pairs
    inventory = tuple({id(d): d for p in pairs for d in (p.source, p.target)}.values())
    reserved = [(inspector._Origin(_B_MODULE, "Eval", name, "reserved", name, "test"),
                 _B_IMPORTS, formal._reserved_candidate(v2_synthetic_asts[name]))
                for name in ("equal", "finGoal")]
    proofs = census._Plan(inventory, pairs, tuple(reserved))
    monkeypatch.setattr(census, "_prepare_plans", lambda _: nullcontext((physical, proofs, v2_kernel)))
    result = census.run_v2_one_shot_census(**kwargs)
    events = _events(kwargs)
    assert result["a_status"] == result["b_status"] == "COMPLETED", events[-1]
    assert census._passes_v2(result["arena_a"])
    assert result["arena_b"]["opportunities_total"] > 0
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


def test_neutral_intervened_origins_never_read_statistical_or_reserved_targets(tmp_path, monkeypatch):
    arena, data = _synthetic_measurements(("3",))
    for i, origin in enumerate(arena.pop("unmodified")):
        arena["base_bundles"].append(dict(origin, stream_kind="intervened", stratum=("S-", "C0")[i]))
    arena["unmodified"] = []
    rows = data["3"]
    monkeypatch.setattr(census, "parse_arena_a", lambda *_: {"measurements": rows})
    identities = list(census._row_identities(tmp_path, arena))
    assert len(identities) == len(rows)
    views = v2_manifest.partition_evidence_views(identities)
    for identity in views[v2_manifest.CONFIRMATION_STAT_VIEW]:
        rows[identity[-1]].fields["Compressive_Strength"] = "forbidden"
    source = arena["sources"]["3"]
    with pytest.raises(ValueError, match="identity mismatch"):
        census._screened(tmp_path, arena, "3", "evidence")
    source["table_sha256"] = _table_hash(rows)
    results = census._screened(tmp_path, arena, "3", "evidence")
    records = [v for _, v in results if isinstance(v, models.ExactRecord)]
    assert {r.client_id for r in records} == {"c1", "c2"}
    assert len(records) == len(views[v2_manifest.K0_C0_WITNESS_VIEW])
    assert [v for client, v in results if client == "reserved"] == [0, 28, 56]


def test_fan_lag_uses_only_same_configuration_prior_window_and_same_view(tmp_path):
    path = tmp_path / "accelerometer.zip"
    configs = [(1, 20, 24), (2, 10, 3)]
    data = ["wconfid,pctid,x,y,z"]
    for config, speed, windows in configs:
        for i in range(windows):
            data.extend([f"{config},{speed},{i+1},0,0"] * 100)
    with ZipFile(path, "w") as archive:
        archive.writestr("accelerometer (1).csv", "\n".join(data))
    a, b = "[1, 20]", "[2, 10]"
    source = dict(bundles={a: "D2", b: "Eval"}, rows=27)
    lags = census._fan_lags(path, source, {a}, {b})
    expected = {i: i for i in range(1, 24) if all(
        v2_manifest.row_view(("6", "D2", "1_20", j)) == v2_manifest.K0_C0_WITNESS_VIEW
        for j in (i-1, i))}
    assert expected
    assert lags == {**expected, 25: 1, 26: 2}


def test_authorization_replacement_during_manifest_verification_cannot_take_slot(tmp_path, monkeypatch):
    manifest, kwargs = _release(tmp_path, monkeypatch)

    def swap(_):
        kwargs["authorization_path"].write_text("{}")
        return manifest

    monkeypatch.setattr(v2_manifest, "verify_v2_panel_manifest", swap)
    result = census.run_v2_one_shot_census(**kwargs)
    assert result["reason"] == "RELEASE_AUTHORIZATION_REQUIRED"
    assert not kwargs["custody_dir"].exists()


def test_incomplete_result_is_unscored_even_when_first_arena_missed(tmp_path, monkeypatch):
    _, kwargs = _release(tmp_path, monkeypatch)
    monkeypatch.setattr(census, "_evaluate_a", lambda *_: (_gate(False), {}))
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
        return _gate(True), {}

    monkeypatch.setattr(census, "_evaluate_a", tamper)
    report = census.run_v2_one_shot_census(**kwargs)
    assert report["verdict"] == "HOLD" and report["a_status"] == report["b_status"] == "UNSCORED"
    assert _slot(kwargs).exists()
    assert _events(kwargs)[1]["demands"][0]["claim"] == "original"


def test_linked_sandia_view_retains_sweep_and_original_row_at_repeated_voltage(tmp_path):
    db = tmp_path / "AnonDB.csv"
    db.write_text("Mod_ID,Make,Model,Cell_Wafer_Type\n1,M,A,mono\n2,M,B,mono\n")
    path = tmp_path / "IV.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("IV/1_cal.csv", ",V,I\n0,0,0\n1,4,0\n")
        for suffix in ("one", "two"):
            archive.writestr(f"IV/2_{suffix}.csv", ",V,I\nfirst,1,0\nsecond,1,1\n")
    positions = list(census._sweep_positions({"meta": db, "points": path}, {"M_A": "Cal", "M_B": "D1"}))
    assert [(mod, v) for mod, v, _ in positions[2:]] == [("2", 1)]*4
    assert [p for _, _, p in positions[2:]] == [
        (f"IV/2_{suffix}.csv", index, row) for suffix in ("one", "two")
        for index, row in enumerate(("first", "second"))]


def test_view_linking_respects_missing_days_and_does_not_cross_into_confirmation(tmp_path, monkeypatch):
    arena, measurements = _synthetic_measurements(("R1",))
    rows = measurements["R1"][:64]
    for i, row in enumerate(rows):
        # Only the first five consecutive days share a physical time series.
        row.fields["Timestamp"] = f"2013-01-{(i % 5)+1:02} 00:00:00"
        rows[i] = replace(row, unit_id="u" if i < 5 else str(i))
    rows[4].fields["Timestamp"] = "2013-01-07 00:00:00"
    source = arena["sources"]["R1"]
    source.update(splits={"D1": {"rows": len(rows)}}, rows=len(rows), table_sha256=_table_hash(rows))
    monkeypatch.setattr(census, "parse_arena_a", lambda *_: {"measurements": rows})
    records = census._screened(tmp_path, arena, "R1", "evidence")
    witnesses = {link[3][3]: link[4] for link, _ in records}
    for i in range(5):
        is_witness = lambda j: v2_manifest.row_view(("R1", "D1", "u", j)) == v2_manifest.K0_C0_WITNESS_VIEW
        linked = i in (1, 2, 3)
        assert (i in witnesses) == (is_witness(i) and (not linked or is_witness(i - 1)))
        if i in witnesses:
            assert witnesses[i] == (("R1", "D1", "u", i-1) if linked else None)
