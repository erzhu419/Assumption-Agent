"""Independent Turn-23 release checks for frozen Bench2Drive /2 reports."""
import math
from statistics import fmean
from types import MappingProxyType

import b2d_v6_prospective_eval as ev
import b2d_v6_release_gate as v1


RELEASE_GATE_PROTOCOL = "b2d-v6-release-gate/2"
G4_B2DN_POLICY = "g4-b2dn-two-way-superiority/1"
G4_B2DN_PRIMARY = {"Delta_1": (10.0, 0.10), "Delta_2": (3.0, 0.03)}
G4_B2DN_SECONDARY = {"Delta_1": (5.0, 0.05), "Delta_2": (3.0, 0.03)}
G4_B2DS_PRIMARY = {"Delta_1": (3.0, 0.03), "Delta_2": (1.0, 0.01), "Delta_3": (1.0, 0.01)}
_BASE, _EMG, _FULL = ev.TRACK_ARMS["B2D-N"]
_SAFETY = ("ped", "lay", "out", "veh")


def _control(row, key):
    value = ev._command(row, key)
    if value.keys() != {"throttle", "brake", "steer"}:
        raise ValueError("unexpected control fields in " + key)
    return value


def _check_replay(witness, row, rid, reference_steps_by_route):
    if (witness.get("ref_replay_exact") is not True or witness.get("resolved", True) is not True
            or witness.get("coupled_through_divergence", True) is not True):
        raise ValueError(f"inexact or unresolved replay on {rid}")
    for key in ("diverged", "episode_finalized"):
        if type(witness.get(key)) is not bool:
            raise ValueError(f"invalid {key} on {rid}")
    total = ev._count(witness.get("total_reference_steps"), "total_reference_steps")
    if total == 0 or ("total_steps" in row and ev._count(row["total_steps"], "total_steps") != total):
        raise ValueError(f"total_reference_steps mismatch on {rid}")
    checked = ev._count(witness.get("ticks_checked"), "ticks_checked")
    if not witness["diverged"]:
        if ("first_div_step" not in witness or witness["first_div_step"] is not None
                or witness.get("first_divergence_tick") is not None
                or not witness["episode_finalized"] or checked != total):
            raise ValueError(f"incomplete or contradictory non-divergence on {rid}")
        return

    tick = ev._count(witness.get("first_div_step", witness.get("first_divergence_tick")), "first_div_step")
    if "first_divergence_tick" in witness and ev._count(
            witness["first_divergence_tick"], "first_divergence_tick") != tick:
        raise ValueError(f"conflicting divergence ticks on {rid}")
    if tick >= total or checked != tick + 1:
        raise ValueError(f"invalid first_div_step or ticks_checked on {rid}")
    ref = _control(witness, "u_ref")
    if ref == _control(witness, "u_shadow"):
        raise ValueError(f"equal commands at reported divergence on {rid}")
    if reference_steps_by_route is not None:
        steps = reference_steps_by_route.get(rid)
        if not isinstance(steps, list) or len(steps) != total:
            raise ValueError(f"reference step coverage mismatch on {rid}")
        if _control(v1._object(steps[tick], "reference step"), "u_applied") != ref:
            raise ValueError(f"u_ref disagrees with u_applied on {rid}")


def verify_exact_g3_witnesses(reference_per_route, shadow_witnesses_by_route, *, contrast_name,
                              expected_mode, expected_binding=None, reference_steps_by_route=None):
    """Compute Pilot16 ceilings only from exact, correctly paired shadow replays."""
    if contrast_name not in v1._PILOT16:
        raise ValueError("unknown Pilot16 contrast_name")
    arm, family, minimum_points, minimum_failures = v1._PILOT16[contrast_name]
    ev._text(expected_mode, "expected_mode")
    if expected_mode.split("_", 1)[0] != family or (family == "emg" and expected_mode != "emg"):
        raise ValueError("expected_mode disagrees with contrast_name")
    if not v1._object(reference_per_route, "reference_per_route"):
        raise ValueError("empty reference_per_route")
    witnesses = v1._object(shadow_witnesses_by_route, "shadow_witnesses_by_route")
    binding = ev.canonical_digest(expected_binding) if expected_binding is not None else None
    differing, gains = [], []
    unsuccessful = 0
    for rid, row in reference_per_route.items():
        ds, sr = v1._scores(v1._object(row, f"reference scores for {rid}"))
        witness = v1._object(witnesses.get(rid), f"shadow witness for {rid}")
        if witness.get("reference_arm") != arm or witness.get("mode") != expected_mode:
            raise ValueError(f"reference_arm or mode mismatch on {rid}")
        if binding is not None and ev.canonical_digest(witness.get("controller_binding")) != binding:
            raise ValueError(f"controller_binding mismatch on {rid}")
        _check_replay(witness, row, rid, reference_steps_by_route)
        if witness["diverged"]:
            differing.append(rid)
            gains.append(100 - ds)
            unsuccessful += int(sr == 0)
    n, points = len(reference_per_route), math.fsum(gains)
    return dict(contrast_name=contrast_name, expected_mode=expected_mode, n=n, D=differing,
                U_DS=points / n, U_SR=unsuccessful / n, ds_opportunity_points=points,
                unsuccessful_reference_routes=unsuccessful, verified_witnesses=n,
                pilot16_pass=points >= minimum_points and unsuccessful >= minimum_failures)


def verify_hardware_assignment(hardware_records, expected_routes, primary_arms):
    """Check route coverage and physical GPU pairing separately for each repeat."""
    routes = {ev._route_id(rid) for rid in expected_routes}
    primary = set(primary_arms)
    if not routes or not primary:
        raise ValueError("empty expected routes or primary arms")
    groups, assignments = {}, {}
    for record in hardware_records:
        row = v1._object(record, "hardware record")
        rid = ev._route_id(row.get("route_id"))
        repeat = ev._count(row.get("repeat_idx", 0), "repeat_idx")
        for field in ("arm", "hostname", "gpu_uuid", "renderer_digest", "attempt_uid"):
            ev._text(row.get(field), field)
        shard = row.get("shard_id")
        if isinstance(shard, str):
            ev._text(shard, "shard_id")
        else:
            ev._count(shard, "shard_id")
        seed = ev._count(row.get("seed"), "seed")
        if row["arm"] not in primary:
            continue
        key = repeat, rid
        settings = row["hostname"], row["gpu_uuid"], shard, row["renderer_digest"], seed
        if assignments.setdefault(key, settings) != settings:
            raise ValueError(f"hardware assignment mismatch on repeat {repeat}, route {rid}")
        groups.setdefault(key, set()).add(row["arm"])
    repeats = {repeat for repeat, rid in groups}
    if not repeats or groups.keys() != {(repeat, rid) for repeat in repeats for rid in routes}:
        raise ValueError("hardware route coverage mismatch")
    for key, arms in groups.items():
        if arms != primary:
            raise ValueError(f"missing primary arms {sorted(primary - arms)} on {key}")
    hosts = sorted({settings[0] for settings in assignments.values()})
    if len(hosts) > 2:
        raise ValueError("hardware assignment exceeds the two-host pool")
    return dict(verified=True, n_groups=len(groups), hosts=hosts,
                gpu_uuids=sorted({settings[1] for settings in assignments.values()}))


def _event_counts(summary, rows):
    """Use route evidence when present and reject inconsistent pooled counters."""
    def total(key, aggregate, records):
        if not any(key in row for row in records):
            return ev._count(aggregate.get(key), key)
        counts = [ev._count(row.get(key), key) for row in records]
        if key == "progress_failure" and max(counts) > 1:
            raise ValueError("invalid per-route progress_failure")
        value = sum(counts)
        if key in aggregate and ev._count(aggregate[key], key) != value:
            raise ValueError(f"{key} disagrees with route evidence")
        return value

    aggregate = v1._object(summary.get("infractions", {}), "infractions")
    events = [v1._object(row.get("infractions", {}), "infractions") for row in rows]
    return dict(pf=total("progress_failure", summary, rows),
                **{key: total(key, aggregate, events) for key in _SAFETY})


def _distance_km(rows):
    # Bench2Drive route_length is in metres. RC is completion in percent.
    lengths = [row.get("route_length", row.get("meta", {}).get("route_length")) for row in rows]
    if all(length is None for length in lengths):
        return None
    distances = []
    for row, length in zip(rows, lengths):
        metres = ev._number(length, "route_length")
        rc = ev._number(row.get("RC"), "RC")
        if metres <= 0 or not 0 <= rc <= 100:
            raise ValueError("invalid route_length or RC")
        distances.append(metres * rc / 100_000)
    return math.fsum(distances)


def _integrity_ok(report):
    # The frozen evaluator validates step evidence before pooling and omits
    # zero counters. Explicit violations at any reported level still bind.
    try:
        v1._check_execution(report, "report")
        for arm, summary in report["arms"].items():
            v1._check_execution(summary, arm)
            for rid, row in summary["per_route"].items():
                v1._check_execution(row, f"{arm}/{rid}")
    except ValueError:
        return False
    return True


def _paired_contrasts(scores, families, B, seed):
    contrasts = {}
    for name, (left, right) in ev.PRIMARY_CONTRASTS.items():
        pair = dict(left=left, right=right)
        for index, metric in enumerate(("DS", "SR")):
            differences = {rid: values[index] - scores[right][rid][index]
                           for rid, values in scores[left].items()}
            pair[metric] = ev.paired_cluster_bootstrap(differences, families, B, seed, extended=True)
        contrasts[name] = pair
    return contrasts


def evaluate_g4_b2dn_two_way(report, *, family_map=None, B=4000, seed=419, distance_km_by_arm=None):
    """Recompute the route-weighted Full contrasts and family lower bounds.

    A malformed or unpaired sample raises ValueError. A measured regression,
    insufficient gain or nonpositive lower bound returns a failed verdict.
    """
    arms = v1._object(report.get("arms"), "arms")
    scores, counts, distances = {}, {}, {}
    if distance_km_by_arm is None:
        distance_km_by_arm = report.get("distance_km_by_arm")
    for arm in ev.TRACK_ARMS["B2D-N"]:
        summary = v1._object(arms.get(arm), arm)
        rows = v1._object(summary.get("per_route"), arm + ".per_route")
        if not rows or (scores and rows.keys() != scores[_BASE].keys()):
            raise ValueError("missing or unmatched paired routes on " + arm)
        if "route_count" in summary and ev._count(summary["route_count"], "route_count") != len(rows):
            raise ValueError("route_count mismatch on " + arm)
        scores[arm] = {}
        for rid, row in rows.items():
            ev._check_identity(v1._object(row, "per_route row"), arm, rid)
            scores[arm][rid] = v1._scores(row)
        for index, metric in enumerate(("DS", "SR")):
            if metric in summary and ev._number(summary[metric], metric) != fmean(
                    pair[index] for pair in scores[arm].values()):
                raise ValueError(f"{arm} {metric} disagrees with route evidence")
        counts[arm] = _event_counts(summary, rows.values())
        if arm in (_BASE, _FULL):
            distances[arm] = (distance_km_by_arm.get(arm) if distance_km_by_arm is not None
                              else _distance_km(rows.values()))

    # The Pilot16 sidecar carries kilometres separately from rounded rates.
    if (distance_km_by_arm is None and all(km is None for km in distances.values())
            and "distance_normalized_infractions" in report):
        normalized = v1._object(report["distance_normalized_infractions"], "distance_normalized_infractions")
        distances = {arm: ev._number(v1._object(normalized.get(arm), arm).get("km_driven"), "km_driven")
                     for arm in (_BASE, _FULL)}
    if distance_km_by_arm is not None or any(km is not None for km in distances.values()):
        for arm, km in distances.items():
            if ev._number(km, "distance_km") <= 0:
                raise ValueError("distance_km must be positive for " + arm)
            counts[arm]["veh_per_km"] = counts[arm]["veh"] / km

    if family_map is None:
        if report.get("sampling_unit", "family") != "family":
            raise ValueError("expected geographic family sampling")
        family_map = report.get("family_assignments")
    if family_map is None:
        raise ValueError("missing geographic family assignments")
    families = ev._family_ids(scores[_BASE], family_map)
    contrasts = _paired_contrasts(scores, families, B, seed)
    safety = all(counts[_FULL][key] <= counts[_BASE][key] for key in counts[_BASE] if key != "pf")
    progress = counts[_FULL]["pf"] <= counts[_BASE]["pf"]
    integrity = _integrity_ok(report)

    def passes(thresholds):
        return safety and progress and integrity and all(
            contrasts[name][metric]["estimate"] >= minimum
            and contrasts[name][metric]["ci95_lower_one_sided"] > 0
            for name, minima in thresholds.items()
            for metric, minimum in zip(("DS", "SR"), minima))

    return dict(g4_policy=G4_B2DN_POLICY, G4_pass=passes(G4_B2DN_PRIMARY),
                secondary_5ds_5pp_pass=passes(G4_B2DN_SECONDARY), contrasts=contrasts,
                safety_pass=safety, progress_pass=progress, integrity_pass=integrity,
                counts_by_arm=counts,
                emergency_safety_delta={k: counts[_FULL][k] - counts[_EMG][k] for k in counts[_EMG]})


def _check_arm_bindings(lockbox, official, binding, observed):
    key = "controller_bindings_by_arm"
    if observed is None and all(key not in child["runtime_pins"] for child in (lockbox, official)):
        return
    declared = v1._object(lockbox["runtime_pins"].get(key), key)
    target = v1._object(official["runtime_pins"].get(key), key)
    if observed is not None:
        v1._object(observed, "observed_bindings_by_arm")
    base, emg, full = lockbox["primary_arms"]
    for arm in (base, emg, full):
        if (arm not in declared or arm not in target
                or ev._canonical(declared[arm]) != ev._canonical(target[arm])):
            raise ValueError("cross-stage controller_binding mismatch on " + arm)
        if observed is not None and (arm not in observed or
                                     ev._canonical(observed[arm]) != ev._canonical(declared[arm])):
            raise ValueError("observed controller_binding mismatch on " + arm)
    if declared[base] is not None or v1._object(declared[emg], emg).get("effective_controller_mode") != "emg":
        raise ValueError("invalid baseline or emergency controller_binding")
    telemetry = v1._object(declared[full], full)
    for field in ("effective_controller_mode", "separate_physical_clock", *v1._BINDING_DIGESTS):
        if ev._canonical(telemetry.get(field)) != ev._canonical(binding[field]):
            raise ValueError("full controller_binding mismatch in " + field)


def _check_semantics(lockbox, official, observed):
    # _read_registration_v2 binds every common pin (including analysis, seeds,
    # commits and retry limits) to the same validated parent_digest.
    for key in ("primary_arms", "secondary_arms", "descriptive_bridge_arms"):
        if lockbox[key] != official[key]:
            raise ValueError("cross-stage mismatch in " + key)
    binding = v1._effective_controller_binding(lockbox, official)
    pins, other = lockbox["runtime_pins"], official["runtime_pins"]
    sensor = lockbox["track"] == "B2D-N"
    if sensor:
        for key in ("vad_ckpt_sha256", "perception_adapter_version", "resolved_inference_only_pipeline",
                    "renderer_digest"):
            if key not in pins or ev._canonical(pins[key]) != ev._canonical(other.get(key)):
                raise ValueError("cross-stage mismatch in " + key)

    base, emg, full = lockbox["primary_arms"]
    modes = {base: None, emg: "emg", full: binding["effective_controller_mode"]}
    for arm, mode in modes.items():
        config = lockbox["arm_configs"][arm].copy()
        target = official["arm_configs"][arm].copy()
        for item in (config, target):
            item.pop("telemetry_dir", None)
        if ev._canonical(config) != ev._canonical(target):
            raise ValueError("cross-stage arm_configs mismatch on " + arm)
        if config.get("arm" if sensor else "arm_name") != arm:
            raise ValueError("incorrect arm identity on " + arm)
        if config.get("effective_controller_mode", "emg" if arm == emg else None) != mode:
            raise ValueError("effective_controller_mode mismatch on " + arm)
    _check_arm_bindings(lockbox, official, binding, observed)
    return binding


def _check_reported_contrasts(report, recomputed):
    """Check supplied /2 estimates and one-sided limits against the registered draws."""
    if "contrasts" not in report:
        return
    reported = v1._object(report["contrasts"], "contrasts")
    for name, pair in recomputed.items():
        source = v1._object(reported.get(name), name)
        for side in ("left", "right"):
            if source.get(side, pair[side]) != pair[side]:
                raise ValueError(f"G4 {name} arm mismatch")
        for metric in ("DS", "SR"):
            stats = v1._object(source.get(metric), metric)
            for key in ("estimate", "ci95_lower_one_sided"):
                if key in stats and ev._number(stats[key], key) != pair[metric][key]:
                    raise ValueError(f"G4 {name} {metric} {key} disagrees with route evidence")


def authorize_official_220_v2(parent_manifest, lockbox_child, lockbox_receipt, g4_gate_receipt,
                              official_child, *, hardware_records=None, observed_bindings_by_arm=None):
    """Authorize the matched Official child only on a verified, passing Lockbox report."""
    try:
        parent = ev._read_registration_v2(parent_manifest, parent=True)
        lockbox = ev._read_registration_v2(lockbox_child)
        official = ev._read_registration_v2(official_child)
        report = v1._receipt(lockbox_receipt, "lockbox_receipt")
        gate = v1._receipt(g4_gate_receipt, "g4_gate_receipt")
        digest, gate_digest = ev.canonical_digest(report), ev.canonical_digest(gate)
    except (OSError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError(f"invalid release input: {exc}") from exc

    if lockbox["stage"] != "lockbox_63" or official["stage"] != "official_220":
        raise ValueError("expected lockbox_63 and official_220 children")
    if any(child["parent_digest"] != parent["manifest_sha256"] for child in (lockbox, official)):
        raise ValueError("parent_digest mismatch")
    track = lockbox["track"]
    if official["track"] != track:
        raise ValueError("registration track mismatch")
    binding = _check_semantics(lockbox, official, observed_bindings_by_arm)
    v1._check_predecessor(lockbox, report, official, digest)
    if gate.get("lockbox_receipt_digest") != digest:
        raise ValueError("G4 lockbox_receipt_digest mismatch")
    arms, order = v1._check_coverage(lockbox, report)
    if arms.keys() != lockbox["arm_configs"].keys():
        raise ValueError("unregistered lockbox arms")
    v1._check_attempts(report)
    if hardware_records is not None:
        verify_hardware_assignment(hardware_records, order, lockbox["primary_arms"])
    if track == "B2D-N":
        if gate.get("g4_policy", G4_B2DN_POLICY) != G4_B2DN_POLICY:
            raise ValueError("G4 policy mismatch")
        analysis = lockbox["analysis"]
        result = evaluate_g4_b2dn_two_way(report, B=analysis["B"], seed=analysis["seed"])
        _check_reported_contrasts(report, result["contrasts"])
        passed = result["G4_pass"]
    else:
        passed = v1._recompute_g4(track, report, arms, order)
    if gate.get("G4_pass") is not True or not passed:
        raise ValueError("G4_pass must be true and agree with recomputed G4")

    receipt = dict(protocol=RELEASE_GATE_PROTOCOL, authorized=True, track=track, stage=official["stage"],
                   parent_digest=parent["manifest_sha256"], lockbox_receipt_digest=digest,
                   g4_gate_receipt_digest=gate_digest, recomputed_g4=passed,
                   effective_controller_binding_digest=ev.canonical_digest(binding))
    if track == "B2D-N":
        receipt["g4_policy"] = G4_B2DN_POLICY
    for prefix, child in (("lockbox", lockbox), ("official", official)):
        for key in ("manifest_sha256", "route_xml_sha256", "family_map_sha256"):
            receipt[prefix + "_" + key] = child[key]
    for key in ("primary_arm_id", "effective_controller_mode", "separate_physical_clock",
                "controller_commit", *v1._BINDING_DIGESTS):
        receipt[key] = binding[key]
    receipt["receipt_sha256"] = ev.canonical_digest(receipt)
    return MappingProxyType(receipt)
