"""Offline V7 checks for registered /2 releases and developmental repeats.

Use the V6 script import path (scripts/hegel_contingency) and PYTHONPATH=src:scripts.
Hardware rows cover selected attempts only. An attempt history can mark excluded
attempts with selected=False. The selected records can also be the runner rows.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
from statistics import fmean
import sys
from types import MappingProxyType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import b2d_v6_prospective_eval as ev
import b2d_v6_release_gate as v1
import b2d_v6_release_gate_v2 as v2


RELEASE_GATE_PROTOCOL = "b2d-v7-release-gate/1"
V7_DEV_SCREEN_POLICY = "v7-three-arm-dev-screen/1"
V7_ARMS = ("VAD_NATIVE", "VAD_TRACKER_ONLY", "VAD_V7_MANEUVER")
V7_DEV_THRESHOLDS = {"FULL_MINUS_NATIVE": (5.0, 0.05), "FULL_MINUS_TRACKER": (3.0, 0.03)}


def _cell(row):
    arm = ev._text(row.get("arm_id", row.get("arm")), "arm_id")
    if row.get("arm", arm) != arm:
        raise ValueError("conflicting arm and arm_id")
    return ev._count(row.get("repeat_idx"), "repeat_idx"), ev._route_id(row.get("route_id")), arm


def _index_attempts(records, hardware=False):
    indexed = {}
    for row in records or ():
        v1._object(row, "attempt or hardware record")
        uid = ev._text(row.get("attempt_uid"), "attempt_uid")
        if not hardware and row.get("selected", True) is False:
            if row.get("unresolved_contact") or row.get("first_contact_frame") is not None:
                raise ValueError("cannot discard a contact-bearing attempt " + uid)
            continue
        if uid in indexed:
            raise ValueError("duplicate attempt_uid " + uid)
        if not hardware:
            if row.get("selected", True) is not True or row.get("failure_origin", "completed") not in (
                    "completed", "driving_failure"):
                raise ValueError("unscored selected attempt " + uid)
            if (row.get("failure_class") == "infra_crash" or row.get("terminal_or_cancelled") == "cancelled"
                    or ("telemetry_digest" in row and not row["telemetry_digest"]) or not _integrity_ok(row)):
                raise ValueError("invalid acquisition or missing telemetry on " + uid)
        indexed[uid] = row
    if not indexed:
        raise ValueError("missing hardware_records" if hardware else "missing selected attempt_records")
    return indexed


def verify_v7_hardware_and_attempt_join(hardware_records, attempt_records, expected_routes, primary_arms,
                                        *, allowed_hosts, expected_renderer_digest, expected_seed,
                                        expected_worker_bindings_by_arm):
    """Join by UID, then require exactly one selection per repeat, route and arm."""
    routes = {ev._route_id(rid) for rid in expected_routes}
    arms = set(primary_arms)
    workers = v1._object(expected_worker_bindings_by_arm, "expected_worker_bindings_by_arm")
    if not routes or not arms or not allowed_hosts or isinstance(allowed_hosts, str):
        raise ValueError("missing routes, primary arms or allowed_hosts")
    ev._text(expected_renderer_digest, "expected_renderer_digest")
    ev._count(expected_seed, "expected_seed")
    for arm in arms:
        ev._text(workers.get(arm), "expected worker_binding_digest for " + arm)
    hardware = _index_attempts(hardware_records, hardware=True)
    attempts = _index_attempts(attempt_records)
    if hardware.keys() != attempts.keys():
        raise ValueError("hardware and selected attempt_uid sets differ")

    selected, assignments = {}, {}
    for uid, hw in hardware.items():
        attempt = attempts[uid]
        repeat, rid, arm = cell = _cell(hw)
        if cell != _cell(attempt) or arm not in arms or rid not in routes:
            raise ValueError("unexpected or mismatched attempt identity for " + uid)
        rows = selected.setdefault(repeat, {}).setdefault(arm, {})
        if rid in rows:
            raise ValueError(f"multiple selected attempts for {cell}")
        rows[rid] = attempt

        host = ev._text(hw.get("hostname"), "hostname")
        if host not in allowed_hosts:
            raise ValueError("unregistered hostname " + host)
        gpu = ev._text(hw.get("gpu_uuid", hw.get("physical_gpu_uuid")), "gpu_uuid")
        adapter = ev._count(hw.get("vulkan_adapter"), "vulkan_adapter")
        shard = hw.get("shard_id")
        if isinstance(shard, str):
            ev._text(shard, "shard_id")
        else:
            ev._count(shard, "shard_id")
        renderer = ev._text(hw.get("renderer_digest"), "renderer_digest")
        seed = ev._count(hw.get("seed"), "seed")
        if "worker_binding_digest" not in hw and "worker_binding_digest" not in attempt:
            raise ValueError("missing worker_binding_digest for " + uid)
        # A runner record carries these fields too. Neither side may contradict
        # the registered settings or the physical placement of the other side.
        vad_gpu = ev._text(hw.get("vad_gpu_uuid", attempt.get("vad_gpu_uuid", gpu)), "vad_gpu_uuid")
        pins = dict(hostname=host, gpu_uuid=gpu, physical_gpu_uuid=gpu, vad_gpu_uuid=vad_gpu,
                    carla_gpu_uuid=gpu, vulkan_adapter=adapter, shard_id=shard, shard=shard,
                    renderer_digest=expected_renderer_digest, seed=expected_seed,
                    worker_binding_digest=workers[arm])
        for key, value in pins.items():
            if hw.get(key, value) != value or attempt.get(key, value) != value:
                raise ValueError(f"{key} mismatch on {uid}")
        placement = (host, gpu, adapter, shard, renderer, seed, vad_gpu)
        if assignments.setdefault((repeat, rid), placement) != placement:
            raise ValueError(f"hardware assignment mismatch on repeat {repeat}, route {rid}")

    if len(attempts) != len(selected) * len(routes) * len(arms):
        raise ValueError("incomplete matched route, repeat or arm coverage")
    return dict(verified=True, n_groups=len(assignments), n_attempts=len(attempts), selected=selected,
                hosts=sorted({a[0] for a in assignments.values()}),
                gpu_uuids=sorted({a[1] for a in assignments.values()}))


def reconstruct_canonical_families(expected_routes, canonical_family_map, expected_family_map_canonical_digest):
    """Reconstruct assignments from the entire pinned document, including its metadata."""
    v1._object(canonical_family_map, "canonical_family_map")
    if ev.canonical_digest(canonical_family_map) != expected_family_map_canonical_digest:
        raise ValueError("canonical family map digest mismatch")
    routes = [ev._route_id(rid) for rid in expected_routes]
    if not routes or len(set(routes)) != len(routes):
        raise ValueError("empty or duplicate expected routes")
    return ev._family_ids(routes, canonical_family_map)


def _check_families(report, families):
    if report.get("sampling_unit", "family") != "family" or report.get("family_assignments") != families:
        raise ValueError("family_assignments disagree with the canonical family map")


def _verified_result(row, expected):
    """Use the acquisition checkpoint bytes or a canonical selected row."""
    uid = ev._text(row.get("attempt_uid"), "attempt_uid")
    digest = ev._text(expected.get(uid), "expected result_digest for " + uid)
    if row.get("result_digest", digest) != digest:
        raise ValueError("result_digest mismatch on " + uid)
    if "result_file" not in row:
        body = {key: val for key, val in row.items() if key != "result_digest"}
        if ev.canonical_digest(body) != digest:
            raise ValueError("canonical result_digest mismatch on " + uid)
        return row

    try:
        raw = Path(ev._text(row["result_file"], "result_file")).read_bytes()
    except OSError as exc:
        raise ValueError("missing selected result_file on " + uid) from exc
    if sha256(raw).hexdigest() != digest:
        raise ValueError("checkpoint result_digest mismatch on " + uid)
    batch = v1._object(ev._decode(raw), "result checkpoint")
    records = v1._object(batch.get("_checkpoint"), "_checkpoint").get("records")
    if not isinstance(records, list) or len(records) != 1:
        raise ValueError("expected one selected CARLA route on " + uid)
    record = v1._object(records[0], "CARLA record")
    if (ev._route_id(record.get("route_id")) != ev._route_id(row.get("route_id"))
            or record.get("attempt_uid", uid) != uid):
        raise ValueError("selected CARLA route identity mismatch on " + uid)
    scores = v1._object(record.get("scores"), "CARLA scores")
    if "RC" in row and row["RC"] != scores.get("score_route"):
        raise ValueError("selected CARLA RC mismatch on " + uid)
    return record


def _distance(row, expected):
    if expected is not None:
        row = _verified_result(row, expected)
    length = row.get("route_length", (row.get("meta") or {}).get("route_length"))
    if length is None and "distance_km" in row:
        km = ev._number(row["distance_km"], "distance_km")
        if expected is None or km <= 0:
            raise ValueError("distance_km requires a verified digest and positive distance")
        return km
    metres = ev._number(length, "route_length")
    rc = ev._number(row.get("RC", (row.get("scores") or {}).get("score_route")), "RC")
    if metres <= 0 or not 0 <= rc <= 100:
        raise ValueError("invalid route_length or RC")
    return metres * rc / 100_000


def compute_mandatory_exposure_km(selected_route_records_by_arm, *, expected_result_digests_by_attempt=None):
    """Sum driven km from per-route metres and completion percentages.

    Each arm contains a list of records or a route-indexed mapping. Digest pins
    identify either an isolated result_file or the canonical row without its
    own result_digest. A direct distance_km requires a pin.
    """
    records = v1._object(selected_route_records_by_arm, "selected_route_records_by_arm")
    if len(records) < 2:
        raise ValueError("missing reference or full route records")
    totals = {}
    for arm, rows in records.items():
        if isinstance(rows, dict):
            rows = rows.values()
        if not rows:
            raise ValueError("missing route records for " + arm)
        km = math.fsum(_distance(v1._object(row, "selected route record"),
                                 expected_result_digests_by_attempt) for row in rows)
        if not math.isfinite(km) or km <= 0:
            raise ValueError("nonpositive or invalid total distance_km for " + arm)
        totals[arm] = km
    return totals


def _matched_exposure(repeats, selected, primary, expected_digests=None):
    """Tie the scored rows and any frozen /2 ledger selection to the same joined UIDs."""
    if repeats.keys() != selected.keys():
        raise ValueError("repeat coverage mismatch between report and acquisition")
    base, _, full = primary
    records, digests = {base: [], full: []}, {}
    for k, report in repeats.items():
        arms = v1._object(report.get("arms"), "arms")
        ledger = report.get("attempt_ledger") or {}
        logged = {entry["attempt_uid"]: entry for entry in ledger.get("attempts", [])}
        for arm in primary:
            summary = v1._object(arms.get(arm), arm)
            rows = v1._object(summary.get("per_route"), arm + ".per_route")
            if (rows.keys() != selected[k][arm].keys()
                    or summary.get("route_count", len(rows)) != len(rows)):
                raise ValueError("unmatched routes on " + arm)
            for rid, row in rows.items():
                ev._check_identity(v1._object(row, "route row"), arm, rid)
                attempt = selected[k][arm][rid]
                uid = attempt["attempt_uid"]
                if (row.get("attempt_uid", uid) != uid or row.get("arm_id", arm) != arm
                        or row.get("repeat_idx", k) != k):
                    raise ValueError("scored attempt identity mismatch on " + uid)
                if "selected" in ledger and ledger["selected"].get(arm, {}).get(rid) != uid:
                    raise ValueError("attempt_ledger.selected mismatch on " + uid)
                if logged and uid not in logged:
                    raise ValueError("selected attempt missing from attempt_ledger on " + uid)
                for key in ("result_digest", "telemetry_digest"):
                    values = {record[key] for record in (row, attempt, logged.get(uid, {})) if key in record}
                    if len(values) > 1:
                        raise ValueError(key + " mismatch on " + uid)
                if arm not in records:
                    continue
                digest = attempt.get("result_digest")
                if expected_digests is not None:
                    if digest is not None and digest != expected_digests.get(uid):
                        raise ValueError("selected result_digest mismatch on " + uid)
                    digest = expected_digests.get(uid)
                digests[uid] = ev._text(digest, "selected result_digest on " + uid)
                evidence = dict(row, attempt_uid=uid)
                if "result_file" in attempt:
                    evidence.update(result_file=attempt["result_file"], route_id=rid)
                records[arm].append(evidence)
    return compute_mandatory_exposure_km(records, expected_result_digests_by_attempt=digests)


def _non_regression(counts, distance, base, full):
    for arm in (base, full):
        counts[arm]["veh_per_km"] = counts[arm]["veh"] / distance[arm]
    safety = all(counts[full][key] <= counts[base][key] for key in (*v2._SAFETY, "veh_per_km"))
    return safety, counts[full]["pf"] <= counts[base]["pf"]


def authorize_official_220_v7(parent_manifest, lockbox_child, lockbox_receipt, g4_gate_receipt,
                              official_child, *, hardware_records=None, attempt_records=None,
                              canonical_family_map=None, observed_bindings_by_arm=None,
                              allowed_hosts=None, expected_worker_bindings_by_arm=None,
                              expected_renderer_digest=None, expected_seed=None,
                              expected_result_digests_by_attempt=None):
    """Authorize a registered /2 child only after all three V7 evidence checks."""
    if not observed_bindings_by_arm:
        raise ValueError("missing observed_bindings_by_arm")
    parent = ev._read_registration_v2(parent_manifest, parent=True)
    lock = ev._read_registration_v2(lockbox_child)
    official = ev._read_registration_v2(official_child)
    report = v1._receipt(lockbox_receipt, "lockbox_receipt")
    gate = v1._receipt(g4_gate_receipt, "g4_gate_receipt")
    if lock["stage"] != "lockbox_63" or official["stage"] != "official_220":
        raise ValueError("expected lockbox_63 and official_220 children")
    if any(child["parent_digest"] != parent["manifest_sha256"] for child in (lock, official)):
        raise ValueError("parent_digest mismatch")
    track, primary = lock["track"], lock["primary_arms"]
    if track != official["track"]:
        raise ValueError("registration track mismatch")
    binding = v2._check_semantics(lock, official, observed_bindings_by_arm)
    digest = ev.canonical_digest(report)
    v1._check_predecessor(lock, report, official, digest)
    if gate.get("lockbox_receipt_digest") != digest:
        raise ValueError("G4 lockbox_receipt_digest mismatch")
    arms, order = v1._check_coverage(lock, report)
    if arms.keys() != lock["arm_configs"].keys():
        raise ValueError("unregistered lockbox arms")
    v1._check_attempts(report)
    families = reconstruct_canonical_families(order, canonical_family_map, lock["family_map_sha256"])
    _check_families(report, families)
    renderer, seed = ev._registered_renderer(lock), lock["seeds"]["traffic_manager_seed"]
    if expected_renderer_digest is not None and expected_renderer_digest != renderer:
        raise ValueError("renderer_digest disagrees with registration")
    if expected_seed is not None and expected_seed != seed:
        raise ValueError("seed disagrees with registration")
    joined = verify_v7_hardware_and_attempt_join(
        hardware_records, attempt_records, order, primary, allowed_hosts=allowed_hosts,
        expected_renderer_digest=renderer, expected_seed=seed,
        expected_worker_bindings_by_arm=expected_worker_bindings_by_arm)
    selected = joined["selected"]
    if len(selected) != 1:
        raise ValueError("a /2 lockbox report must cover exactly one matched repeat")
    distance = _matched_exposure({next(iter(selected)): report}, selected, primary,
                                 expected_result_digests_by_attempt)
    base, _, full = primary
    if track == "B2D-N":
        if gate.get("g4_policy", v2.G4_B2DN_POLICY) != v2.G4_B2DN_POLICY:
            raise ValueError("G4 policy mismatch")
        analysis = lock["analysis"]
        result = v2.evaluate_g4_b2dn_two_way(report, family_map=families, distance_km_by_arm=distance,
                                             B=analysis["B"], seed=analysis["seed"])
        v2._check_reported_contrasts(report, result["contrasts"])
        counts, passed = result["counts_by_arm"], result["G4_pass"]
    else:
        counts = {a: v2._event_counts(arms[a], arms[a]["per_route"].values()) for a in (base, full)}
        passed = (v1._recompute_g4(track, report, arms, order)
                  and all(_non_regression(counts, distance, base, full)))
    if gate.get("G4_pass") is not True or not passed:
        raise ValueError("G4_pass must agree with recomputed G4 including veh_per_km")

    receipt = dict(protocol=RELEASE_GATE_PROTOCOL, authorized=True, track=track, stage=official["stage"],
                   parent_digest=parent["manifest_sha256"], lockbox_receipt_digest=digest,
                   g4_gate_receipt_digest=ev.canonical_digest(gate), recomputed_g4=passed,
                   effective_controller_binding_digest=ev.canonical_digest(binding),
                   verified_attempts=joined["n_attempts"],
                   base_km=distance[base], full_km=distance[full],
                   base_veh_per_km=counts[base]["veh_per_km"], full_veh_per_km=counts[full]["veh_per_km"])
    if track == "B2D-N":
        receipt["g4_policy"] = v2.G4_B2DN_POLICY
    for prefix, child in (("lockbox", lock), ("official", official)):
        for key in ("manifest_sha256", "route_xml_sha256", "family_map_sha256"):
            receipt[prefix + "_" + key] = child[key]
    for key in ("primary_arm_id", "effective_controller_mode", "separate_physical_clock",
                "controller_commit", *v1._BINDING_DIGESTS):
        receipt[key] = binding[key]
    receipt["receipt_sha256"] = ev.canonical_digest(receipt)
    return MappingProxyType(receipt)


def _integrity_ok(row):
    try:
        v1._check_execution(row, "developmental screen")
    except ValueError:
        return False
    if "attempt_ledger" in row:
        try:
            v1._check_attempts(row)
        except ValueError:
            return False
    return (row.get("attempt_selection_verified", True) is True
            and not any(row.get(key) for key in ("telemetry_violation", "unresolved_contact",
                                                 "unresolved_telemetry_violations",
                                                 "unresolved_acquisition_violations")))


def _screen_contrast(scores, full, reference, families, groups, B, seed):
    contrast = dict(left=full, right=reference)
    for index, metric in enumerate(("DS", "SR")):
        paired = {k: {rid: arms[full][rid][index] - arms[reference][rid][index] for rid in families}
                  for k, arms in scores.items()}
        # Average paired repeats within each route before resampling whole families.
        differences = {rid: fmean(delta[rid] for delta in paired.values()) for rid in families}
        contrast[metric] = ev.paired_cluster_bootstrap(differences, families, B, seed)
        if metric == "DS":
            contrast["repeat_ds"] = {k: fmean(delta.values()) for k, delta in paired.items()}
            contrast["family_loo_ds"] = ev._leave_one_out(differences, groups, "by_family")["by_family"]
    return contrast


def evaluate_v7_dev_screen(report, *, canonical_family_map, expected_family_map_digest,
                           hardware_records, attempt_records, allowed_hosts, expected_renderer_digest,
                           expected_seed, expected_worker_bindings_by_arm, B=4000, seed=419):
    """Evaluate two or three matched developmental repeats.

    A report has family_assignments and a repeats list. Each repeat carries
    repeat_idx and /2-style arms[arm].per_route[route_id] scores. Recovery
    metadata belongs on the full route row or in its telemetry object.
    Invalid pairings raise ValueError. Measured failures return a verdict.
    """
    runs = v1._object(report, "report").get("repeats")
    if not isinstance(runs, list) or len(runs) not in (2, 3):
        raise ValueError("expected two or three matched repeats")
    repeats = {}
    for run in runs:
        k = ev._count(v1._object(run, "repeat").get("repeat_idx"), "repeat_idx")
        if k in repeats or v1._object(run.get("arms"), "arms").keys() != set(V7_ARMS):
            raise ValueError("duplicate repeat or wrong developmental arms")
        repeats[k] = run
    native, tracker, full = V7_ARMS
    routes = v1._object(v1._object(runs[0]["arms"][native], native).get("per_route"), "per_route")
    families = reconstruct_canonical_families(routes, canonical_family_map, expected_family_map_digest)
    _check_families(report, families)
    joined = verify_v7_hardware_and_attempt_join(
        hardware_records, attempt_records, routes, V7_ARMS, allowed_hosts=allowed_hosts,
        expected_renderer_digest=expected_renderer_digest, expected_seed=expected_seed,
        expected_worker_bindings_by_arm=expected_worker_bindings_by_arm)
    distance = _matched_exposure(repeats, joined["selected"], V7_ARMS)

    groups = defaultdict(set)
    for rid, family in families.items():
        groups[family].add(rid)
    scores, recoveries = {}, set()
    counts = {arm: Counter() for arm in (native, full)}
    integrity = _integrity_ok(report)
    for k, run in repeats.items():
        if "family_assignments" in run:
            _check_families(run, families)
        integrity &= _integrity_ok(run)
        scores[k] = {}
        for arm, summary in run["arms"].items():
            rows = summary["per_route"]
            scores[k][arm] = {rid: v1._scores(row) for rid, row in rows.items()}
            if arm in counts:
                counts[arm].update(v2._event_counts(summary, rows.values()))
            integrity &= _integrity_ok(summary)
            for rid, row in rows.items():
                telemetry = v1._object(row.get("telemetry", row), "telemetry")
                integrity &= _integrity_ok(row) and _integrity_ok(telemetry)
                metadata = v1._object(telemetry.get("metadata", telemetry), "telemetry metadata")
                if (arm == full and metadata.get("verified_progress_recovery") is True
                        and metadata.get("maneuver_owner") == "v7_maneuver"
                        and metadata.get("verified_return_or_abort") is True):
                    recoveries.add(families[rid])

    contrasts = {name: _screen_contrast(scores, full, ref, families, groups, B, seed)
                 for name, ref in (("FULL_MINUS_NATIVE", native), ("FULL_MINUS_TRACKER", tracker))}
    gain = all(contrasts[name][metric]["estimate"] >= minimum
               for name, minima in V7_DEV_THRESHOLDS.items()
               for metric, minimum in zip(("DS", "SR"), minima))
    stable = sum(all(pair["repeat_ds"][k] > 0 for pair in contrasts.values()) for k in repeats) >= 2
    loo = len(groups) >= 2 and all(min(pair["family_loo_ds"].values()) > 0 for pair in contrasts.values())
    recovery = len(recoveries) >= 2
    safety, progress = _non_regression(counts, distance, native, full)
    return dict(protocol=RELEASE_GATE_PROTOCOL, policy=V7_DEV_SCREEN_POLICY, n_repeats=len(repeats),
                dev_screen_pass=all((gain, stable, loo, recovery, safety, progress, integrity)),
                contrasts=contrasts, gain_pass=gain, stability_pass=stable, loo_pass=loo,
                recovery_pass=recovery, recovery_families=sorted(recoveries), integrity_pass=integrity,
                safety_pass=safety, progress_pass=progress, counts_by_arm=counts, distance_km_by_arm=distance)
