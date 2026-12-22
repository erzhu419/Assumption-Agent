"""Synthetic admission, calendar and panel receipts. No workflow data is needed."""

import ast
import json
from collections import Counter
from copy import deepcopy
from datetime import date, timedelta
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from hegel_dual.stage0 import arena_a_v2_partition_custodian as audit
from hegel_dual.stage0 import k0_3_manifest
from hegel_dual.stage0.k0_catalog import ARENA_A_SOURCES


_SPLITS = ("Cal", "D1", "D2", "Eval")
_FOLDS = ["R1", "7", "4", "1", "6", "5", "3", "8"]
# Non-Cal cells are invented. Column sums match the preserved split denominators.
_ROWS = {
    "1": (17173, 15500, 16100, 16600),
    "3": (266, 240, 250, 274),
    "4": (599, 500, 515, 591),
    "5": (3275, 2480, 4800, 3355),
    "6": (390, 390, 390, 360),
    "7": (3423, 3600, 3700, 3800),
    "8": (56020, 27861, 99281, 147797),
    "R1": (14306, 25000, 30000, 33000),
}
_ANON_PATH = "workflow/stage0_k0/raw_cache/arena_a/01_sandia/AnonDB.csv"


def _digest(raw):
    return sha256(raw).hexdigest()


def _unpack(panel):
    return (*map(json.loads, panel[:4]), panel[4])


def _bind(screening, manifest, report, masks, anondb):
    """Rebuild synthetic commitments after deliberately changing a fixture."""
    arena = manifest["arena_a"]
    for roster in (screening, arena):
        receipt = roster["sources"]["1"]["assets"][0]["receipt"]
        receipt.update(sha256=_digest(anondb), bytes=len(anondb))
    screen_raw = json.dumps(screening, ensure_ascii=False, indent=2).encode() + b"\n"
    masks["source_screening_sha256"] = arena["source_screening_sha256"] = _digest(screen_raw)
    masks["masks_sha256"] = _digest(audit.canonical_json(masks["masks"]))
    for rank, calendar in masks["masks"].items():
        arena["sources"][rank].update(eligible_dates=calendar,
                                      eligible_dates_sha256=_digest(audit.canonical_json(calendar)))
    mask_raw = audit.canonical_json(masks)
    manifest["eligibility_masks_file_sha256"] = manifest["eligibility_masks_sha256"] = _digest(mask_raw)
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = report["manifest_sha256"] = _digest(audit.canonical_json(manifest))
    return screen_raw, audit.canonical_json(manifest), audit.canonical_json(report), mask_raw, anondb


def _bundles():
    states = product((100, 20, 3), (100, 90, 80, 73), (0, 1, 2), (130, 115, 100, 90))
    keys = {
        "1": [f"{i % 3 + 1}_{i + 1}" for i in range(33)],
        "3": [str(i + 1) for i in range(24)],
        "4": [json.dumps(state) for state in states],
        "6": [json.dumps(pair) for pair in product((1, 2, 3), range(15, 100, 5))],
    }
    groups = {rank: {key: _SPLITS[i % 4] for i, key in enumerate(labels)}
              for rank, labels in keys.items()}
    groups["5"] = {str(i + 1): _SPLITS[i * 4 // 10] for i in range(10)}
    groups["7"] = {f"{cluster}:{2013 + i}": split
                   for i, split in enumerate(_SPLITS) for cluster in range(3)}
    groups["8"] = {str((i + 55) % 98 + 1): _SPLITS[4 * i // 98] for i in range(98)}
    groups["R1"] = {f"cluster_{(i + 7) % 16}": _SPLITS[i // 4] for i in range(16)}
    return groups


def _calendar(rank, i, bundles, summary, mask):
    """Build complete calendars, with a different set of active clients each year."""
    if rank == "7":
        year = 2013 + i
        start, stop = date(year, 3 if i == 0 else 1, 3), date(year, 12, 31)
        units = [f"Site{n:02}" for n in range(12)]
        season = {11, 12, 1, 2}
    elif rank == "8":
        year = 1980 + 10 * i
        start = date(year, 10, 2)
        stop = min(date(year + 10, 9, 30), date(2019, 12, 31))
        regions = [int(g) for g, split in bundles.items() if split == _SPLITS[i]]
        units = [str(1000 * regions[n % len(regions)] + n + 1)
                 for n in range((110, 58, 193, 310)[i])]
        season = {11, 12, 1, 2, 3}
    else:
        year = 2011 + i
        start, stop = date(year, 1, 2), date(year, 12, 31)
        active = [f"MT_{n+1:03}" for n in range(370)
                  if bundles[f"cluster_{n % 16}"] == _SPLITS[i]]
        units = active[:(40, 80, 92, 92)[i]]
        season = {6, 7, 8, 12, 1, 2}
    days = [start + timedelta(days=d) for d in range(0, (stop - start).days + 1, 7 if rank == "8" else 1)]
    if rank == "R1":
        dst = {day for day in days if day.month in (3, 10) and day.weekday() == 6 and day.day >= 25}
        days = [day for day in days if day not in dst and day - timedelta(days=1) not in dst]
    size, extra = divmod(summary["rows"], len(units))
    windows = [days[:n - 1] + days[-1:] for n in (size, size + 1)]
    challenge = 0
    for n, unit in enumerate(units):
        window = windows[n < extra]
        mask.setdefault(unit, []).extend(day.isoformat() for day in window)
        challenge += sum(day.month in season for day in window)
    summary.update(first=days[0].isoformat(), last=days[-1].isoformat(),
                   core=summary["rows"] - challenge, challenge=challenge)


def _source(spec, bundles, calendars):
    rank = spec.rank
    counts = Counter(bundles.values())
    splits = {}
    for i, (split, rows) in enumerate(zip(_SPLITS, _ROWS[rank], strict=True)):
        core = rows // 2
        if rank == "4":
            core = 30 if i == 0 else 0
        if rank == "5":
            core = (rows, rows, 800, 0)[i]
        summary = dict(rows=rows, groups=counts[split], core=core, challenge=rows - core)
        if rank == "5":
            batches = [int(k) for k, owner in bundles.items() if owner == split]
            summary.update(first=min(batches), last=max(batches))
        if rank in calendars:
            _calendar(rank, i, bundles, summary, calendars[rank])
        splits[split] = summary
    receipts = []
    for path in ([_ANON_PATH, _ANON_PATH.replace("AnonDB.csv", "IV.zip")] if rank == "1"
                 else [f"workflow/stage0_k0/raw_cache/arena_a/{rank}/synthetic.bin"]):
        url = ("https://data.openei.org/files/8378/" if rank == "1" else "https://example.invalid/")
        receipt = dict(url=url + path.split("/")[-1], sha256=_digest(path.encode()), bytes=1,
                       source=spec.name, tag=spec.version, code="FETCH_OK")
        receipts.append(dict(path=path, receipt=receipt, members={}))
    units = {"1": 134, "3": 800, "4": 2205, "5": 13910, "6": 51}
    source = dict(name=spec.name, version=spec.version, license=spec.license,
                  grouping_key=spec.grouping_key, challenge_regime=spec.challenge_regime,
                  primary_response=spec.primary_response, exclusions=list(spec.mandatory_exclusions),
                  rows=sum(_ROWS[rank]), groups=len(bundles), splits=splits, bundles=bundles,
                  units=len(calendars[rank]) if rank in calendars else units[rank],
                  assets=receipts, audit={}, code="ELIG_PASS")
    if rank == "1":
        source["audit"]["cal_modules"] = 110
    if rank == "7":
        source["station_members"] = {
            f"PRSA_Data_{station}_20130301-20170228.csv": _digest(station.encode())
            for station in calendars[rank]}
    if rank == "8":
        source["audit"]["input_gauges"] = 671
    if rank == "R1":
        source["audit"]["input_clients"] = 370
    return source


@pytest.fixture(scope="module")
def panel():
    calendars = {rank: {} for rank in ("7", "8", "R1")}
    groups = _bundles()
    catalog = {source.rank: source for source in ARENA_A_SOURCES}
    sources = {r: _source(catalog[r], groups[r], calendars) for r in _ROWS}
    models = [model for model, owner in groups["1"].items() if owner == "Cal"]
    models = [models[i % len(models)] for i in range(110)] + [
        model for model, owner in groups["1"].items() if owner != "Cal"]
    anondb = ("Mod_ID,Make,Model,Cell_Wafer_Type\n" + "".join(
        f"Module{i},{model.replace('_', ',')},Type{i % 2}\n"
        for i, model in enumerate(models))).encode()
    screening = dict(selected=list(_ROWS), folds=_FOLDS, sources=sources, verified=True, status="PASS")
    arena = deepcopy(screening)
    screening["sources"]["2"] = dict(code="REJ_UNAVAILABLE")
    arena.update(total_groups=388, total_rows=531836)
    k0_3_manifest._assign("A", arena)
    archives = {rank: {item["receipt"]["url"]: item["receipt"]["sha256"]
                       for item in sources[rank]["assets"]} for rank in calendars}
    masks = dict(protocol_version="v2.0", masks=calendars, raw_archive_sha256s=archives)
    manifest = dict(
        protocol_version="v2.0", git_head="c3832ce123a1a23affb31e86c5a2f8c368c3344b",
        randomization_mode="INDEPENDENT_ENTROPY_COMMITTED",
        pre_randomization_commitment_sha256="7c0464468db4b1bf1ab903fe8986facd51936082633f29f94a7e569aa6b1d5cd",
        randomization_entropy_hex="1978ac84a0fd305412c6319acce25a54c83b27bd3620fe37104ab7a866519b3a",
        cost_plan=dict(budget=51, fixed_cost=1, probe_cost=2),
        evidence_views={"K0_C0_WITNESS_VIEW": dict(count=115394, sha256="a" * 64),
                        "CONFIRMATION_STAT_VIEW": dict(count=279697, sha256="b" * 64)},
        arena_a=arena, arena_b={}, power_audit={})
    report = dict(verdict="HOLD", a_status="COMPLETED", b_status="COMPLETED",
                  arena_a=dict(opportunities_total=49, distinct_groups=4, unmodified_opportunities=8,
                               transition_candidates=1), arena_b={}, diagnostic_controls={},
                  auditor_log_sha256="c" * 64)
    return _bind(screening, manifest, report, masks, anondb)


_VIEWS = ("K0_C0_WITNESS_VIEW", "CONFIRMATION_STAT_VIEW", "ADAPTIVE_DISCOVERY_VIEW", "UNSEEN_EVAL_VIEW")
_ROLES = ("R1", "R2", "nested_tuning", "unseen_eval")


@pytest.fixture(scope="module")
def result(panel):
    return audit.audit_arena_a_partition(*panel, enforce_production_pins=False)


def test_frozen_inventory_and_provenance(result, panel):
    audit.verify_export_sanitization(result)
    assert result["schema_version"] == "hegel_dual.a_v2.partition_audit_receipt.v1"
    assert result["authorization_scope"] == "TURN12_ARENA_A_OUTCOME_BLIND_PARTITION_AUDIT"
    assert result["reviewed_git_head"] == "1ebc0a7d30ad896753b3f86e0df53c73c491f9a4"
    assert result["doc_successor_git_head"] == "66d85d88e316fa055882aeea2df63da02f86d1f7"
    assert result["turn12_ruling_sha256"] == "dac7265ee3f384d99c85f7671439f3b121121681ec1dd58702e3f28a29743e49"
    assert result["stage1_protocol_sha256"] == "1b8c2ad94bacdbc5628cf6fd4f1f5a9f434c2a0ce000095c18829c96416217dc"
    assert result["reader_sha256"] == _digest(Path(audit.__file__).read_bytes())
    assert result["policy_sha256"] == _digest(audit.canonical_json(audit._POLICY))
    assert result["elapsed_seconds"] >= 0 and result["finished_at_utc"] >= result["started_at_utc"]
    assert len(result["code_sha256"]) == 5
    assert result["production_pins_enforced"] is False
    assert result["input_sha256"][audit._MANIFEST] == json.loads(panel[2])["manifest_sha256"]
    assert result["input_sha256"]["AnonDB.csv"] == _digest(panel[-1])
    inv = result["frozen_inventory"]
    assert inv["reconciliation"] == {_VIEWS[0]: 115394, _VIEWS[1]: 279697,
                                     "Cal": 95452, "non_cal_excluded_remainder": 41293}
    assert inv["total_rows"] == sum(inv["reconciliation"].values()) == 531836
    assert inv["total_groups"] == 388
    assert inv["split_rows"] == dict(Cal=95452, D1=75571, D2=155036, Eval=205777)
    assert inv["selected"] == list(_ROWS) and inv["folds"] == _FOLDS
    assert inv["cal_rows_by_project"] == {r: row[0] for r, row in _ROWS.items()}
    assert inv["base_bundles"] == 40 and inv["strata"] == {"C0": 20, "S-": 20}
    assert inv["base_bundles_per_project"] == dict(D1=2, D2=2, Eval=1)
    assert inv["outer_folds"] == inv["transition_clients"] == inv["reserved_eval_clients"] == 8
    assert inv["impossible_twins"] == inv["resolvable_twins"] == inv["unmodified"] == 10
    assert inv["cost_plan"] == dict(budget=51, fixed_cost=1, probe_cost=2)
    assert (inv["confirmation_designs"], inv["probes_per_design"], inv["slack_per_design"]) == (20, 25, 0)
    assert inv["pre_randomization_commitment_sha256"].startswith("7c046446")
    assert inv["randomization_entropy_hex"].startswith("1978ac84")
    assert inv["census"] == dict(json.loads(panel[2])["arena_a"], verdict="HOLD",
                                 manifest_sha256=result["input_sha256"][audit._MANIFEST])
    counters = result["prohibited_actions"]
    assert {"responses_read", "cal_responses_read", "covariates_read", "witness_records_read",
            "confirmation_records_read", "non_cal_residual_rows_read", "d1_d2_eval_records_read",
            "power_audit_schedules_read", "reveal_orders_read", "ctmr_holdout_reads",
            "eligibility_mask_exporter_reruns", "live_role_assignments", "custody_reservations",
            "live_llm_calls"} <= counters.keys()
    assert set(counters.values()) == {0}
    assert result["real_release_authorized"] is False


def test_all_six_pairs_old_views_first(result):
    matrix = result["separation_matrix"]
    assert [tuple(p["views"]) for p in matrix] == list(combinations(_VIEWS, 2))
    for p in matrix:
        assert p["row_status"] == p["row_separation_status"]
        assert p["lineage_status"] == p["lineage_separation_status"]
    frozen = matrix[0]
    assert frozen["scope"] == "historical_frozen"
    assert (frozen["row_status"], frozen["lineage_status"]) == ("clear", "unknown")
    assert frozen["blocks_real_release_under_stage1_s2"] is True
    assert frozen["has_authenticated_lineage_attestation"] is False
    assert "parser ordinal" in frozen["basis"] and "unit_id" in frozen["basis"]
    for pair in matrix[1:]:
        assert pair["scope"] == "prospective_cal_backed" and pair["prospective_capacity_only"] is True
    for pair in matrix[1:5]:
        assert (pair["row_status"], pair["lineage_status"]) == ("clear", "overlapping")
        assert pair["per_project_lineage_status"] == {
            "1": "overlapping", "3": "unknown", "4": "overlapping", "5": "overlapping",
            "6": "overlapping", "7": "overlapping", "8": "clear", "R1": "clear"}
    assert matrix[5]["row_status"] == matrix[5]["lineage_status"] == "unknown"


def test_cal_exposure_dependencies_and_windows(result):
    projects = result["projects"]
    assert projects.keys() == _ROWS.keys()
    for r, project in projects.items():
        assert project["project_rank"] == r
        assert project["cal_rows"] == _ROWS[r][0] == project["cal_core_rows"] + project["cal_challenge_rows"]
        assert project["prior_exposure_deductions"]["exposed_cal_groups"] == (9 if r == "1" else 0)
        assert project["unresolved_checks_requiring_raw_access"]
        if r in ("3", "4", "5", "6"):
            assert project["cal_units_verified"] is None
            assert project["cal_units_status"] == "unresolved_without_raw_access"
            assert "RAW_COVARIATE_COUPLED_NO_CAL_SIDECAR" in project["structural_constraints_and_deficits"]
    sandia = projects["1"]
    assert sandia["cal_groups_raw"] == 9 and sandia["cal_module_count"] == 110
    assert sandia["shared_make_count"] == sandia["cal_make_count"] == 3
    assert sandia["cal_cell_wafer_type_count"] == 2
    assert sandia["prior_exposure_deductions"]["unexposed_cal_groups"] == 0
    assert sandia["prior_exposure_deductions"]["exposed_cal_rows"] == 17173
    assert sandia["prior_exposure_deductions"]["exposed_cal_modules"] == 110
    flags = {r: p["structural_constraints_and_deficits"] for r, p in projects.items()}
    assert flags["1"] == ["CAL_EXPOSED_FOR_KNEE_AND_ROW_SELECTION", "SHARED_MAKE_ACROSS_SPLITS"]
    assert "FULL_PANEL_WARD_CLUSTERING" in flags["3"]
    assert projects["3"]["compilation_lineage_status"] == "overlapping"
    assert projects["4"]["physical_rigs"] == 1
    assert projects["4"]["cal_core_rows"] > 0 and projects["4"]["d1_d2_eval_core_rows"] == 0
    assert "CORE_ROWS_ONLY_IN_CAL_ZERO_IN_D1_D2_EVAL" in flags["4"]
    assert "cal_healthy_core_groups" not in projects["4"]
    assert "ONLY_ONE_HEALTHY_CORE_GROUP_IN_CAL" not in flags["4"]
    assert projects["5"]["cal_batches"] == [1, 2, 3]
    assert projects["5"]["cal_drift_groups"] == projects["5"]["cal_challenge_rows"] == 0
    assert "SINGLE_SENSOR_ARRAY_ACROSS_SPLITS" in flags["5"]
    assert projects["6"]["physical_fans"] == 1
    assert "SINGLE_PHYSICAL_FAN_ACROSS_SPLITS" in flags["6"]
    assert "recurring_weight_configurations" not in projects["6"]
    assert "ALL_WEIGHT_CONFIGS_RECUR_ACROSS_SPLITS" not in flags["6"]
    assert projects["7"]["cal_units_verified"] == 12 and projects["7"]["cal_groups_raw"] == 3
    assert projects["7"]["cal_time_window"] == dict(first="2013-03-03", last="2013-12-31")
    assert projects["8"]["cal_groups_raw"] == 25 and projects["8"]["cal_units_verified"] == 110
    assert projects["8"]["cal_gauges_per_region"] == [5] * 10 + [4] * 15
    assert projects["8"]["cal_time_window"] == dict(first="1980-10-02", last="1990-09-27")
    assert projects["R1"]["cal_groups_raw"] == 4 and projects["R1"]["cal_units_verified"] == 40
    assert projects["R1"]["cal_time_window"] == dict(first="2011-01-02", last="2011-12-31")
    assert projects["R1"]["synchronous_calendar_year_caveat"] is True


def test_joint_capacity_without_role_reuse(result):
    assert result["disposition"] == "HOLD_LEGACY_LINEAGE_UNRESOLVED_AND_CAL_INSUFFICIENT"
    assert "independently acquired" in result["recommendation"]
    assert "separately reviewed design" in result["recommendation"]
    capacity = result["capacity"]
    assert capacity["minimum_disjoint_families_per_role"] == dict.fromkeys(_ROLES, 1)
    assert [f["held_out"] for f in capacity["outer_folds"]] == _FOLDS
    for fold in capacity["outer_folds"]:
        assert set(fold["training"]) == set(_ROWS) - {fold["held_out"]}
        assert fold["projects_passing_strict_4_roles"] == ["8", "R1"]
        assert fold["projects_failing_strict_4_roles"] == ["1", "3", "4", "5", "6", "7"]
        assert fold["projects_passing_nominal_4_roles"] == ["3", "4", "6", "8", "R1"]
        assert fold["projects_failing_nominal_4_roles"] == ["1", "5", "7"]
        assert set(fold["fold_level_bottlenecks"]) == set(fold["projects_failing_strict_4_roles"])
        projects = fold["per_project"]
        assert projects == capacity["per_project"]
        assert [projects[r]["usable_independent_families_strict"] for r in _ROWS] == [0] * 6 + [25, 4]
        assert [projects[r]["usable_independent_families_nominal_grouping"] for r in _ROWS] == [
            0, 6, 36, 0, 13, 3, 25, 4]
        assert projects["7"]["nominal_family_shortfall"] == 1
        assert projects["R1"]["synchronous_calendar_year_caveat"] is True
        assert projects["R1"]["jointly_supportable_roles_strict"] == 4


def test_no_decoder_sees_a_sealed_value(panel, result, monkeypatch):
    screen, manifest, report, masks, catalog = _unpack(panel)
    secret = "MUST_NEVER_DECODE"
    manifest["power_audit"] = dict(cases=[dict(block_rows=[secret], block_ids=[secret],
                                               paid_probes=[secret], reveal_order=[secret])])
    manifest["arena_b"] = {"opaque": secret}
    manifest["lineage_attestation"] = {"lineage_status": "clear", "invented": secret}
    manifest["power_audit"]["opaque"] = '}, "manifest_sha256":"fake", "arena_a":{'
    report["diagnostic_controls"] = {"score": secret}
    screen["sources"]["2"]["other"] = secret
    mask = masks["masks"]
    for unit, days in mask["7"].items():
        mask["7"][unit] = [d if d.startswith("2013-") else d[:5] + secret for d in days]
    for gauge in mask["8"]:
        if not 56 <= int(gauge) // 1000 <= 80:
            mask["8"][gauge] = {"invalid": secret}
    for client, days in mask["R1"].items():
        if not days[0].startswith("2011-"):
            mask["R1"][client] = [days[0][:5] + secret]
    # Invalid UTF-8 makes accidental decoding of any non-Cal identifier fatal.
    catalog = catalog.replace(b"Module110,", b"\xff,").replace(b"Module111,", b"\xfe,")
    poisoned = _bind(screen, manifest, report, masks, catalog)
    original = audit._load

    def trap(raw):
        assert secret.encode() not in (raw.encode() if isinstance(raw, str) else raw)
        return original(raw)

    monkeypatch.setattr(audit, "_load", trap)
    observed = audit.audit_arena_a_partition(*poisoned, enforce_production_pins=False)
    assert observed["separation_matrix"][0]["has_authenticated_lineage_attestation"] is False
    assert observed["projects"] == result["projects"]
    assert observed["capacity"] == result["capacity"]
    output = audit.canonical_json(observed)
    for value in (secret, "Site01", "Module0", "MT_008"):
        assert value.encode() not in output
    for field in ("cases", "block_rows", "block_ids", "reveal_order", "paid_probes"):
        assert audit.canonical_json(field) + b":" not in output


def test_hydraulic_and_fan_keys_are_opaque_even_during_assignment_checks(panel, result, monkeypatch):
    screen, manifest, report, masks, catalog = _unpack(panel)
    arena = manifest["arena_a"]
    for rank, prefix in (("4", "hyd_group_"), ("6", "fan_group_")):
        owners = screen["sources"][rank]["bundles"].values()
        bundles = {f"{prefix}{i}": owner for i, owner in enumerate(owners)}
        screen["sources"][rank]["bundles"] = arena["sources"][rank]["bundles"] = bundles
    k0_3_manifest._assign("A", arena)
    poisoned = _bind(screen, manifest, report, masks, catalog)
    original = audit._load

    def trap(raw):
        data = raw.encode() if isinstance(raw, str) else raw
        assert b"hyd_group_" not in data and b"fan_group_" not in data
        return original(raw)

    monkeypatch.setattr(audit, "_load", trap)
    for rank in ("4", "6"):
        source = screen["sources"][rank]
        facts = audit._project_facts(rank, source, {}, None)
        assert audit._project(rank, facts, False) == result["projects"][rank]
    observed = audit.audit_arena_a_partition(*poisoned, enforce_production_pins=False)
    assert observed["projects"] == result["projects"]
    assert observed["prohibited_actions"]["covariates_read"] == 0


@pytest.mark.parametrize("rank", ["4", "6"])
def test_opaque_client_commitments_bind_identity_and_ownership(panel, rank):
    arena = json.loads(panel[1])["arena_a"]
    raw = {key: audit.canonical_json(arena[key]) for key in audit._ARENA_FIELDS}
    first, second = [record for record in arena["base_bundles"]
                     if record["group"] == rank and record["split"] == "D1"]
    original = second["client"]
    second["client"] = first["client"]
    raw["base_bundles"] = audit.canonical_json(arena["base_bundles"])
    with pytest.raises(ValueError, match="invalid client ownership"):
        audit._screened_sources(panel[0], raw)
    first["client"] = original
    raw["base_bundles"] = audit.canonical_json(arena["base_bundles"])
    with pytest.raises(ValueError, match="assignment metadata changed"):
        audit._screened_sources(panel[0], raw)


def test_non_cal_gauge_identifiers_are_filtered_in_bytes(monkeypatch):
    regions = {str(i): "Cal" for i in range(25)}
    gauges = {str(1000 * i + 10): ["1980-10-02", "1980-11-06"] for i in range(25)}
    non_cal = ("999111", "9" * 10000)
    gauges.update(dict.fromkeys(non_cal, "sealed"))
    forbidden = {audit.canonical_json(key) for key in non_cal}
    source = dict(bundles={**regions, "999": "D1"}, splits={"Cal": dict(
        rows=50, challenge=25, first="1980-10-02", last="1980-11-06")})
    original = audit._load

    def region_int(token):
        assert token in regions
        return int(token)

    def cal_only(raw):
        assert raw not in forbidden
        return original(raw)

    monkeypatch.setattr(audit, "int", region_int, raising=False)
    monkeypatch.setattr(audit, "_load", cal_only)
    assert audit._calendar("8", audit.canonical_json(gauges), source) == (25, [1] * 25)


def test_beijing_cal_only_calendar_does_not_claim_verified_station_recurrence(panel):
    screen, manifest, report, masks, catalog = _unpack(panel)
    calendar = masks["masks"]["7"]
    for station, days in calendar.items():
        calendar[station] = [day for day in days if day.startswith("2013-")]
    receipt = audit.audit_arena_a_partition(
        *_bind(screen, manifest, report, masks, catalog), enforce_production_pins=False)
    project = receipt["projects"]["7"]
    assert project["cal_verified_stations"] == project["archive_station_files"] == 12
    assert project["station_clusters_in_all_splits"] == 3
    assert project["non_cal_station_recurrence_basis"] == (
        "implied_by_3_cluster_x_4_year_grouping_design_and_12_archive_station_files_non_cal_sealed")
    assert project["structural_constraints_and_deficits"] == [
        "STATION_CLUSTERS_RECUR_ACROSS_ALL_SPLITS_BY_GROUPING_DESIGN",
        "CAL_ONLY_FIRST_RETAINED_YEAR_2013", "FEWER_THAN_4_GROUPS_FOR_4_ROLES"]
    assert "recurring_stations" not in project
    assert "Only Cal station presence is verified" in project["dependency_grouping"]
    assert project["lineage_status"] == "overlapping"
    assert receipt["disposition"] == "HOLD_LEGACY_LINEAGE_UNRESOLVED_AND_CAL_INSUFFICIENT"
    assert receipt["real_release_authorized"] is False


def test_no_census_imports_or_forbidden_reader_paths():
    text = Path(audit.__file__).read_text(encoding="utf-8")
    tree = ast.parse(text)
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    modules.update(n.name for node in ast.walk(tree) if isinstance(node, ast.Import) for n in node.names)
    assert all(m and not m.startswith(("hegel_dual", "k0_", "arena_a_parsers", "zipfile", "subprocess",
                                       "requests", "urllib")) for m in modules)
    assert "export_k0_2_eligibility_masks" not in text
    for name in ("IV.zip", "data.csv", "hydraulic.zip", "gas_drift.zip", "accelerometer.zip",
                 "beijing_aq.zip", "electricity.zip", "k0_v2_power_audit.json",
                 "k0_v2_census_auditor_log.jsonl"):
        assert name not in text
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            assert node.slice.value not in ("power_audit", "cases", "block_rows", "reveal_order", "block_ids")


def test_optional_catalog_and_dynamic_shared_make(panel):
    receipt = audit.audit_arena_a_partition(*panel[:4], enforce_production_pins=False)
    sandia = receipt["projects"]["1"]
    assert sandia["cal_units_verified"] is None and sandia["shared_make_count"] == 3
    assert sandia["prior_exposure_deductions"]["exposed_cal_groups"] == 9
    assert "AnonDB.csv" not in receipt["input_sha256"]
    screen, manifest, report, masks, catalog = _unpack(panel)
    for roster in (screen, manifest["arena_a"]):
        source = roster["sources"]["1"]
        source["bundles"] = {k if s == "Cal" else "other_" + k: s for k, s in source["bundles"].items()}
    k0_3_manifest._assign("A", manifest["arena_a"])
    no_overlap = audit.audit_arena_a_partition(*_bind(screen, manifest, report, masks, catalog)[:4],
                                                enforce_production_pins=False)
    sandia = no_overlap["projects"]["1"]
    assert sandia["shared_make_count"] == 0 and sandia["lineage_status"] == "unknown"
    assert "SHARED_MAKE_ACROSS_SPLITS" not in sandia["structural_constraints_and_deficits"]


def test_hypothetical_control_with_independently_bound_lineage(result):
    inventory = result["frozen_inventory"]
    views = inventory["evidence_views"]
    anchor = inventory["census"]["manifest_sha256"]
    attestation = dict(manifest_sha256=anchor, evidence_views=views, lineage_status="clear",
                       dependency_definition_sha256=_digest(audit.canonical_json(audit._DEPENDENCY)))
    pin = _digest(audit.canonical_json(attestation))
    old = audit._historical_pair(anchor, views, attestation=attestation, trusted_sha256=pin)
    assert old["has_authenticated_lineage_attestation"] and not old["blocks_real_release_under_stage1_s2"]
    with pytest.raises(ValueError):
        audit._historical_pair("0" * 64, views, attestation=attestation, trusted_sha256=pin)
    with pytest.raises(ValueError):
        audit._historical_pair(anchor, views, attestation=attestation, trusted_sha256="0" * 64)
    clean = {r: dict(lineage_status="clear", cal_core_rows=8, cal_challenge_rows=8,
                     prior_exposure_deductions=dict(unexposed_cal_groups=4),
                     structural_constraints_and_deficits=[]) for r in _ROWS}
    sufficient = audit._assess(old, clean)
    assert sufficient["disposition"] == "PROSPECTIVE_CAL_CAPACITY_SUFFICIENT_FOR_DESIGN_REVIEW"
    assert sufficient["capacity"]["projects_failing_strict_4_roles"] == []
    unknown = result["separation_matrix"][0]
    assert audit._assess(unknown, clean)["disposition"] == "HOLD_LEGACY_LINEAGE_UNRESOLVED"
    for key, value in (("lineage_status", "overlapping"), ("cal_challenge_rows", 0), ("cal_core_rows", 0),
                       ("prior_exposure_deductions", {"unexposed_cal_groups": 3})):
        deficient = deepcopy(clean)
        deficient["1"][key] = value
        assert audit._assess(old, deficient)["disposition"] == "HOLD_CAL_INSUFFICIENT_REQUIRE_NEW_INDEPENDENT_COHORTS"
        assert audit._assess(unknown, deficient)["disposition"] == result["disposition"]


@pytest.fixture
def pinned(panel, monkeypatch):
    """Substitute independent fixture pins. There is no unpinned CLI option."""
    for name, digest in ((audit._SCREENING, _digest(panel[0])),
                         (audit._MANIFEST, json.loads(panel[2])["manifest_sha256"]),
                         (audit._REPORT, _digest(panel[2])), (audit._MASKS, _digest(panel[3]))):
        monkeypatch.setitem(audit._PINS, name, digest)
    return panel


def test_default_refuses_unpinned_synthetic_inputs(panel):
    with pytest.raises(ValueError, match="digest mismatch"):
        audit.audit_arena_a_partition(*panel)


@pytest.mark.parametrize("index", range(5), ids=["screening", "manifest", "report", "masks", "catalog"])
def test_individual_pin_mismatch_fails_before_export(pinned, index, monkeypatch):
    data = list(pinned)
    if index == 1:
        data[index] = data[index].replace(b'"power_audit":{}', b'"power_audit":{"opaque":1}')
    else:
        data[index] += b"\n"
    monkeypatch.setattr(audit, "_assemble", lambda *args: pytest.fail("export reached"))
    with pytest.raises(ValueError, match="digest mismatch"):
        audit.audit_arena_a_partition(*data, enforce_production_pins=True)


def test_source_pin_drift_fails_closed(tmp_path, panel):
    code = tmp_path / "hegel_dual/stage0"
    code.mkdir(parents=True)
    (code / "k0_v2_manifest.py").write_bytes(b"# Altered row partition\n")
    with pytest.raises(ValueError, match="reviewed source"):
        audit.audit_arena_a_partition(*panel, code_root=tmp_path, enforce_production_pins=False)


@pytest.mark.parametrize("change", ["extra_list", "list_count", "identical", "unknown", "missing", "duplicate"])
def test_view_commitments_are_only_two_scalar_fields(change, result):
    views = deepcopy(result["frozen_inventory"]["evidence_views"])
    if change == "extra_list":
        views[_VIEWS[0]]["rows"] = [{"secret": True}]
    elif change == "list_count":
        views[_VIEWS[0]]["count"] = ["secret"]
    elif change == "identical":
        views[_VIEWS[1]]["sha256"] = views[_VIEWS[0]]["sha256"]
    elif change == "unknown":
        views["extra"] = {}
    elif change == "missing":
        del views[_VIEWS[0]]["sha256"]
    raw = audit.canonical_json(views)
    if change == "duplicate":
        raw = raw.replace(b'"count":115394', b'"count":1,"count":115394')
    with pytest.raises(ValueError):
        audit._view_commitments(raw)


@pytest.mark.parametrize("changed", ["cost", "entropy", "fold", "base", "natural", "reserved",
                                     "impossible", "resolvable", "census", "denominator", "mask_provenance"])
def test_aggregate_drift_even_after_rebinding(panel, changed):
    screen, manifest, report, masks, catalog = _unpack(panel)
    arena = manifest["arena_a"]
    if changed == "cost":
        manifest["cost_plan"]["budget"] = 52
    elif changed == "entropy":
        manifest["randomization_entropy_hex"] = "1" * 64
    elif changed == "fold":
        arena["outer_folds"][0]["training"][0] = _FOLDS[0]
    elif changed == "base":
        arena["base_bundles"][0]["stratum"] = "S-"
    elif changed == "natural":
        arena["unmodified"][0] = arena["unmodified"][1]
    elif changed == "reserved":
        arena["transition_clients"][0]["split"] = "D1"
    elif changed == "impossible":
        arena["impossible_twins"].pop()
    elif changed == "resolvable":
        arena["resolvable_twins"][0]["probe_allowed"] = False
    elif changed == "census":
        report["arena_a"]["opportunities_total"] += 1
    elif changed == "denominator":
        for source in (screen["sources"]["3"], arena["sources"]["3"]):
            source["splits"]["Cal"]["rows"] += 1
            source["splits"]["Cal"]["core"] += 1
            source["rows"] += 1
    else:
        masks["raw_archive_sha256s"]["8"] = {}
    with pytest.raises(ValueError):
        audit.audit_arena_a_partition(*_bind(screen, manifest, report, masks, catalog), enforce_production_pins=False)


@pytest.mark.parametrize("rank", ["7", "8", "R1"])
def test_missing_cal_date_even_after_rebinding(panel, rank):
    screen, manifest, report, masks, catalog = _unpack(panel)
    days = next(days for days in masks["masks"][rank].values()
                if days[0].startswith({"7": "2013", "8": "1980", "R1": "2011"}[rank]))
    days.pop(4)
    with pytest.raises(ValueError, match="Cal calendar"):
        audit.audit_arena_a_partition(*_bind(screen, manifest, report, masks, catalog), enforce_production_pins=False)


@pytest.mark.parametrize("corrupt", ["extra_field", "missing_module", "duplicate_conflict"])
def test_catalog_whitelist_and_unique_physical_modules(panel, corrupt):
    screen, manifest, report, masks, catalog = _unpack(panel)
    if corrupt == "extra_field":
        catalog = catalog.replace(b"Cell_Wafer_Type", b"Cell_Wafer_Type,V")
    elif corrupt == "missing_module":
        catalog = catalog.replace(b"Module0,1,1", b"Module0,2,2")
    else:
        catalog += b"Module0,1,1,other\n"
    with pytest.raises(ValueError, match="catalog|module"):
        audit.audit_arena_a_partition(*_bind(screen, manifest, report, masks, catalog), enforce_production_pins=False)


@pytest.mark.parametrize("field", ["block_rows", "reveal_order", "y", "response", "covariates", "row_id",
                                    "unit_id", "predictor", "cases", "block_ids", "scores", "paid_probes"])
def test_reject_rehashed_forbidden_field(result, field):
    forged = deepcopy(result)
    forged["capacity"]["outer_folds"][3]["per_project"]["7"][field] = "forbidden"
    forged.pop("body_sha256")
    forged["body_sha256"] = _digest(audit.canonical_json(forged))
    with pytest.raises(ValueError, match="unsafe"):
        audit.verify_export_sanitization(forged)


@pytest.mark.parametrize("change", ["digest", "total", "residual", "cal", "pairs", "label", "legacy",
                                    "capacity", "leak_in_text", "counter", "false_zero", "disposition"])
def test_reject_corrupted_aggregates(result, change):
    forged = deepcopy(result)
    inv = forged["frozen_inventory"]
    if change == "total":
        inv["total_rows"] -= 1
    elif change == "residual":
        inv["reconciliation"]["non_cal_excluded_remainder"] += 1
    elif change == "cal":
        forged["projects"]["7"]["cal_rows"] += 1
    elif change == "pairs":
        forged["separation_matrix"].pop()
    elif change == "label":
        forged["separation_matrix"][1]["row_status"] = "prospective_capacity_only"
    elif change == "legacy":
        forged["separation_matrix"][0]["lineage_status"] = "clear"
    elif change == "capacity":
        forged["capacity"]["per_project"]["5"]["usable_independent_families_strict"] = 4
    elif change == "leak_in_text":
        forged["projects"]["1"]["license"] = "secret identifier"
    elif change in ("counter", "false_zero"):
        forged["prohibited_actions"]["responses_read"] = 1 if change == "counter" else False
    elif change == "disposition":
        forged["disposition"] = "PROSPECTIVE_CAL_CAPACITY_SUFFICIENT_FOR_DESIGN_REVIEW"
    forged.pop("body_sha256")
    forged["body_sha256"] = "0" * 64 if change == "digest" else _digest(audit.canonical_json(forged))
    with pytest.raises(ValueError, match="unsafe"):
        audit.verify_export_sanitization(forged)


def _offline_workflow(tmp_path, monkeypatch, panel):
    root = tmp_path / "workflow"
    monkeypatch.setattr(audit, "_WORKFLOW", root)
    paths = [root / "stage0_k0" / audit._SCREENING,
             *(root / "stage0_k0_v2" / name for name in (audit._MANIFEST, audit._REPORT, audit._MASKS)),
             tmp_path / _ANON_PATH]
    for path, raw in zip(paths, panel, strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return paths


@pytest.mark.parametrize("supplied", [True, False], ids=["operator_key", "ephemeral_key"])
def test_cli_canonical_detached_signature_and_exclusive_files(tmp_path, monkeypatch, pinned, supplied):
    all_paths = _offline_workflow(tmp_path, monkeypatch, pinned)
    allowed = list(all_paths[:4])
    sealed_raw_cache = all_paths[4]
    output = tmp_path / "arena_a_partition_audit_receipt.json"
    signature = output.with_suffix(".sig.json")
    argv = ["--output", str(output)]
    if supplied:
        path = tmp_path / "signing.key"
        path.write_bytes(bytes(range(32)))
        allowed.append(path)
        signature = tmp_path / "detached.json"
        argv.extend(["--signing-key", str(path), "--signature-output", str(signature)])
    original = audit._read_regular
    observed = set()

    def monitored(path, **kwargs):
        target = Path(path)
        if target not in allowed:
            assert target.parent == Path(audit.__file__).parent
            assert target.name in {*audit._CODE, Path(audit.__file__).name}
        observed.add(target)
        return original(path, **kwargs)

    monkeypatch.setattr(audit, "_read_regular", monitored)
    assert audit.main(argv) == 0
    assert observed.issuperset(allowed)
    assert sealed_raw_cache not in observed
    payload, proof = output.read_bytes(), signature.read_bytes()
    receipt, detached = json.loads(payload), json.loads(proof)
    audit.verify_export_sanitization(receipt)
    assert receipt["production_pins_enforced"] is True
    assert payload == audit.canonical_json(receipt) and not payload.endswith(b"\n")
    assert proof == audit.canonical_json(detached) and detached["algorithm"] == "Ed25519"
    assert detached["receipt_sha256"] == _digest(payload)
    assert detached["one_shot_key"] is not supplied
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(detached["public_key_hex"]))
    sig = bytes.fromhex(detached["signature_hex"])
    key.verify(sig, payload)
    if supplied:
        Ed25519PrivateKey.from_private_bytes(bytes(range(32))).public_key().verify(sig, payload)
    with pytest.raises(InvalidSignature):
        key.verify(sig, bytes([payload[0] ^ 1]) + payload[1:])
    with pytest.raises(SystemExit):
        audit.main(argv)
    other = tmp_path / "never-created.json"
    with pytest.raises(SystemExit):
        audit.main(["--output", str(other), "--signature-output", str(signature)])
    assert output.read_bytes() == payload and signature.read_bytes() == proof and not other.exists()


def test_cli_rejects_input_alias_before_open(tmp_path, monkeypatch, pinned):
    paths = _offline_workflow(tmp_path, monkeypatch, pinned)
    alias = paths[3].with_suffix(".backup")
    paths[3].rename(alias)
    paths[3].symlink_to(alias)
    output = tmp_path / "receipt.json"
    with pytest.raises(ValueError, match="links"):
        audit.main(["--output", str(output)])
    assert not output.exists() and not output.with_suffix(".sig.json").exists()


@pytest.mark.parametrize("split", _SPLITS)
def test_hydraulic_core_rows_must_be_present_only_in_cal(panel, split):
    source = json.loads(panel[0])["sources"]["4"]
    bucket = source["splits"][split]
    bucket["core"] = 0 if split == "Cal" else 1
    bucket["challenge"] = bucket["rows"] - bucket["core"]
    with pytest.raises(ValueError):
        audit._project_facts("4", source, {}, None)


@pytest.mark.parametrize("rank", ["4", "5", "6", "7", "R1"])
def test_declared_lineage_requires_matching_group_metadata(panel, rank):
    """A project label by itself cannot supply the required dependency evidence."""
    source = json.loads(panel[0])["sources"][rank]
    groups = source["bundles"]
    if rank in ("4", "6"):
        source["exclusions"] = []
    elif rank == "5":
        groups["7"] = "Cal"
    elif rank == "7":
        groups["1:2016"] = "Cal"
    else:
        groups["cluster_7"] = "D1"
    with pytest.raises(ValueError):
        if rank in ("7", "R1"):
            audit._calendar(rank, b"{}", source)
        else:
            audit._project_facts(rank, source, {}, None)


def test_no_data_path_can_be_used_as_a_signing_key(tmp_path, monkeypatch):
    forbidden = tmp_path / "workflow/stage0_k0_v2/k0_v2_power_audit.json"
    forbidden.parent.mkdir(parents=True)
    forbidden.write_bytes(bytes(32))
    monkeypatch.setattr(audit, "_inputs", lambda: pytest.fail("input acquisition reached"))
    monkeypatch.setattr(audit, "open", lambda *a, **kw: pytest.fail("file opened"), raising=False)
    with pytest.raises(ValueError, match="outside data custody"):
        audit.main(["--output", str(tmp_path / "receipt.json"), "--signing-key", str(forbidden)])

