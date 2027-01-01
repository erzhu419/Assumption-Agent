"""Offline release checks for the frozen Bench2Drive prospective /2 evaluator."""
import math
from pathlib import Path
from statistics import fmean
from types import MappingProxyType

import b2d_v6_prospective_eval as ev


# Minimum paired (DS, SR) gains, with SR expressed as a fraction.
_G4 = {
    "B2D-S": {"Delta_1": (3., .03), "Delta_2": (1., .01), "Delta_3": (1., .01)},
    "B2D-N": {"Delta_1": (10., .10), "Delta_2": (3., .03), "Delta_3": (3., .03)},
}
# Reference arm, shadow mode family, minimum DS points and unsuccessful routes.
_PILOT16 = {
    "Full - VAD": ("VAD", "full", 160, 2),
    "Full - EMG": ("VAD_V6_emg", "full", 48, 1),
    "EMG - VAD": ("VAD", "emg", 48, 1),
}
_BINDING_DIGESTS = ("controller_config_digest", "timing_model_digest", "candidate_bank_digest")


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError("missing or invalid " + field)
    return value


def _receipt(value, field):
    if isinstance(value, (str, Path)):
        value = ev._decode(Path(value).read_bytes())
    return _object(value, field)


def _effective_controller_binding(lockbox, official):
    key = "effective_controller_binding"
    binding = _object(lockbox["runtime_pins"].get(key), key)
    other = _object(official["runtime_pins"].get(key), key)
    if ev.canonical_digest(binding) != ev.canonical_digest(other):
        raise ValueError("effective_controller_binding mismatch")
    if binding.get("primary_arm_id") != lockbox["primary_arms"][2]:
        raise ValueError("primary_arm_id must identify the registered full arm")
    ev._text(binding.get("effective_controller_mode"), "effective_controller_mode")
    if type(binding.get("separate_physical_clock")) is not bool:
        raise ValueError("invalid separate_physical_clock")
    if binding.get("controller_commit") != lockbox["controller_commit"]:
        raise ValueError("effective_controller_binding controller_commit mismatch")
    for field in _BINDING_DIGESTS:
        ev._digest(binding.get(field), field)
    return binding


def _check_predecessor(lockbox, report, official, digest):
    if official["predecessor_receipt_digest"] != digest:
        raise ValueError("predecessor_receipt_digest mismatch")
    if report.get("prospective_authorized") is not True:
        raise ValueError("lockbox is not prospective_authorized")
    origin = _object(report.get("preflight_receipt"), "preflight_receipt")
    if origin.get("manifest_sha256") != lockbox["manifest_sha256"]:
        raise ValueError("preflight_receipt manifest_sha256 mismatch")
    for source in (origin, report):
        for key in ("protocol", "track", "stage", "route_xml_sha256", "family_map_sha256"):
            if key in source and source[key] != lockbox[key]:
                raise ValueError("lockbox receipt mismatch for " + key)
    if "receipt_sha256" in origin:
        body = {key: value for key, value in origin.items() if key != "receipt_sha256"}
        if origin["receipt_sha256"] != ev.canonical_digest(body):
            raise ValueError("preflight_receipt receipt_sha256 mismatch")


def _check_attempts(report):
    ledger = _object(report.get("attempt_ledger"), "attempt_ledger")
    acquisition = _object(ledger.get("acquisition"), "acquisition")
    reconciliation = _object(ledger.get("reconciliation"), "reconciliation")
    for source, flag in ((report, "attempt_selection_verified"), (ledger, "complete"),
                         (acquisition, "comparable"), (reconciliation, "dispatch_verified")):
        if source.get(flag) is not True:
            raise ValueError("lockbox requires verified " + flag)


def _check_execution(row, where):
    # /2 checks telemetry before pooling and doesn't persist all zero counters.
    # An explicit violation at any reported level invalidates that guarantee.
    def check_counts(source, fields):
        for key in fields:
            if key in source and ev._count(source[key], key):
                raise ValueError(f"EVAL-03: {key} on {where}")

    counters = ("feedback_failures", "unmapped_contract_steps")
    check_counts(row, counters + ("eval03_violations", "eval_03_violations", "unresolved_eval03",
                                  "unresolved_eval03_violations", "eval03_unresolved"))
    for key in ("EVAL-03", "eval03"):
        if isinstance(row.get(key), dict):
            check_counts(row[key], counters + ("unresolved", "violations", "unresolved_violations"))
        else:
            check_counts(row, (key,))


def _check_coverage(lockbox, report):
    arms = _object(report.get("arms"), "arms")
    if not arms or lockbox["arm_configs"].keys() - arms.keys():
        raise ValueError("missing registered lockbox arms")
    audit = _object(report.get("scenario_audit"), "scenario_audit")
    by_arm = _object(audit.get("by_arm"), "scenario_audit.by_arm")
    order = ev._registered_order(lockbox)
    for arm in lockbox["primary_arms"]:
        evidence = _object(by_arm.get(arm), "scenario_audit.by_arm." + arm)
        if "routes" in evidence and ev._count(evidence["routes"], "routes") != len(order):
            raise ValueError("scenario_audit route coverage mismatch on " + arm)
    _check_execution(report, "lockbox")
    for arm in lockbox["arm_configs"]:
        summary = _object(arms[arm], arm)
        routes = _object(summary.get("per_route"), arm + ".per_route")
        if ev._count(summary.get("route_count"), "route_count") != len(order) or routes.keys() != set(order):
            raise ValueError("registered route coverage mismatch on " + arm)
        _check_execution(summary, arm)
        for rid, row in routes.items():
            _check_execution(_object(row, "per_route row"), f"{arm}/{rid}")
            if "route_id" in row and ev._route_id(row["route_id"]) != rid:
                raise ValueError(f"per_route identity mismatch on {arm}/{rid}")
    return arms, order


def _scores(row):
    ds, sr = row.get("DS"), row.get("SR")
    if type(ds) not in (int, float) or not 0 <= ds <= 100:
        raise ValueError("invalid per-route DS")
    if type(sr) not in (int, float) or sr not in (0, 1):
        raise ValueError("invalid per-route SR")
    return ds, sr


def _non_regression_counts(summary):
    progress = ev._count(summary.get("progress_failure"), "progress_failure")
    infractions = _object(summary.get("infractions"), "infractions")
    ped = ev._count(infractions.get("ped"), "infractions.ped")
    rows = summary["per_route"].values()
    if any("progress_failure" in row for row in rows):
        flags = [ev._count(row.get("progress_failure"), "progress_failure") for row in rows]
        if max(flags) > 1 or sum(flags) != progress:
            raise ValueError("progress_failure disagrees with route evidence")
    if any("infractions" in row for row in rows):
        events = (_object(row.get("infractions"), "infractions") for row in rows)
        if sum(ev._count(item.get("ped"), "infractions.ped") for item in events) != ped:
            raise ValueError("infractions.ped disagrees with route evidence")
    return progress, ped


def _recompute_g4(track, report, arms, order):
    """Use the same route-weighted paired differences as paired_evaluation."""
    primary = ev.TRACK_ARMS[track]
    base, _, full = primary
    scores = {}
    for arm in primary:
        summary = arms[arm]
        scores[arm] = [_scores(summary["per_route"][rid]) for rid in order]
        for i, metric in enumerate(("DS", "SR")):
            if metric in summary:
                mean = fmean(row[i] for row in scores[arm])
                if type(summary[metric]) not in (int, float) or summary[metric] != mean:
                    raise ValueError(f"{arm} {metric} disagrees with route evidence")
    pairs = ev._contrast_arms(primary)
    contrasts = _object(report.get("contrasts"), "contrasts") if "contrasts" in report else None
    for name, minima in _G4[track].items():
        left, right = pairs[name]
        if contrasts is not None:
            contrast = _object(contrasts.get(name), name)
            if contrast.get("left", left) != left or contrast.get("right", right) != right:
                raise ValueError(f"G4 {name} arm mismatch")
        for i, metric in enumerate(("DS", "SR")):
            estimate = fmean(a[i] - b[i] for a, b in zip(scores[left], scores[right]))
            if estimate < minima[i]:
                raise ValueError(f"G4 {name} {metric} below {minima[i]}")
            if contrasts is not None:
                measured = _object(contrast.get(metric), metric).get("estimate")
                if type(measured) not in (int, float) or measured != estimate:
                    raise ValueError(f"G4 {name} {metric} estimate disagrees with paired scores")

    baseline = _non_regression_counts(arms[base])
    candidate = _non_regression_counts(arms[full])
    for metric, before, after in zip(("progress_failure", "infractions.ped"), baseline, candidate):
        if after > before:
            raise ValueError("G4 regression in " + metric)
    return True


def authorize_official_220(parent_manifest, lockbox_child, lockbox_receipt, g4_gate_receipt,
                           official_child):
    """Bind the official run to a complete same-track Lockbox evaluation and passing G4.

    Each argument may be a JSON object or a path. The returned receipt contains
    only immutable scalar values. Hash its body without receipt_sha256 to verify it.
    """
    try:
        parent = ev._read_registration_v2(parent_manifest, parent=True)
        lockbox = ev._read_registration_v2(lockbox_child)
        official = ev._read_registration_v2(official_child)
        report = _receipt(lockbox_receipt, "lockbox_receipt")
        gate = _receipt(g4_gate_receipt, "g4_gate_receipt")
        digest = ev.canonical_digest(report)
        gate_digest = ev.canonical_digest(gate)
    except (OSError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError(f"invalid release input: {exc}") from exc

    if lockbox["stage"] != "lockbox_63" or official["stage"] != "official_220":
        raise ValueError("expected lockbox_63 and official_220 children")
    if any(child["parent_digest"] != parent["manifest_sha256"] for child in (lockbox, official)):
        raise ValueError("parent_digest mismatch")
    if lockbox["track"] != official["track"]:
        raise ValueError("registration track mismatch")
    binding = _effective_controller_binding(lockbox, official)
    _check_predecessor(lockbox, report, official, digest)
    if gate.get("lockbox_receipt_digest") != digest:
        raise ValueError("G4 lockbox_receipt_digest mismatch")
    arms, order = _check_coverage(lockbox, report)
    _check_attempts(report)
    passed = _recompute_g4(lockbox["track"], report, arms, order)
    if gate.get("G4_pass") is not True or not passed:
        raise ValueError("G4_pass must be true and agree with recomputed G4")

    receipt = dict(authorized=True, track=official["track"], stage=official["stage"],
                   parent_digest=parent["manifest_sha256"],
                   lockbox_manifest_sha256=lockbox["manifest_sha256"],
                   official_manifest_sha256=official["manifest_sha256"],
                   lockbox_route_xml_sha256=lockbox["route_xml_sha256"],
                   lockbox_family_map_sha256=lockbox["family_map_sha256"],
                   official_route_xml_sha256=official["route_xml_sha256"],
                   official_family_map_sha256=official["family_map_sha256"],
                   lockbox_receipt_digest=digest, g4_gate_receipt_digest=gate_digest,
                   effective_controller_binding_digest=ev.canonical_digest(binding),
                   recomputed_g4=passed)
    for key in ("primary_arm_id", "effective_controller_mode", "separate_physical_clock",
                "controller_commit", *_BINDING_DIGESTS):
        receipt[key] = binding[key]
    receipt["receipt_sha256"] = ev.canonical_digest(receipt)
    return MappingProxyType(receipt)


def _diverged(witness, rid):
    if (witness.get("ref_replay_exact") is not True or witness.get("resolved", True) is not True
            or witness.get("coupled_through_divergence", True) is not True):
        raise ValueError(f"unresolved or inexact reference replay on {rid}")
    diverged = witness.get("diverged")
    if "first_divergence_tick" in witness:
        tick = witness["first_divergence_tick"]
        if tick is not None:
            ev._count(tick, "first_divergence_tick")
        observed = tick is not None
        if "diverged" in witness and diverged is not observed:
            raise ValueError(f"contradictory divergence witness on {rid}")
        return observed
    if type(diverged) is not bool:
        raise ValueError(f"missing or invalid divergence witness on {rid}")
    return diverged


def _check_complete_replay(witness, row, rid):
    if witness.get("episode_finalized", True) is not True:
        raise ValueError(f"incomplete shadow witness on {rid}: episode_finalized must be true")
    # Check both totals when supplied so a checkpoint cannot override route coverage.
    for source, field in ((witness, "total_reference_steps"), (row, "total_steps")):
        if field in source:
            checked = ev._count(witness.get("ticks_checked"), "ticks_checked")
            if checked < 1 or checked != ev._count(source[field], field):
                raise ValueError(f"incomplete shadow witness on {rid}: ticks_checked must match {field}")


def compute_g3_opportunity_ceilings(reference_per_route, shadow_witnesses_by_route, *, contrast_name):
    """Bound Pilot16 improvement on routes where shadow and reference commands diverge.

    Each witness must match the contrast's reference arm and shadow mode, with
    ref_replay_exact=True and a boolean diverged or an explicit first_divergence_tick
    (null for no divergence). If both are given they must agree. Only a complete
    replay can establish no divergence. D lists differing routes in reference order.
    """
    name = ev._text(contrast_name, "contrast_name")
    normalized = " - ".join(part.strip().casefold() for part in name.split("-"))
    contrast_name = next((key for key in _PILOT16 if key.casefold() == normalized), None)
    if contrast_name is None:
        raise ValueError("unknown Pilot16 contrast_name")
    reference_arm, family, minimum_points, minimum_failures = _PILOT16[contrast_name]
    if not _object(reference_per_route, "reference_per_route"):
        raise ValueError("empty reference_per_route")
    witnesses = _object(shadow_witnesses_by_route, "shadow_witnesses_by_route")
    differing, gains = [], []
    unsuccessful = 0
    for rid, row in reference_per_route.items():
        witness = _object(witnesses.get(rid), f"shadow witness for {rid}")
        ds, sr = _scores(_object(row, f"reference scores for {rid}"))
        mode = witness.get("mode")
        mode_ok = isinstance(mode, str) and (mode.startswith("full") if family == "full" else mode == "emg")
        if witness.get("reference_arm") != reference_arm or not mode_ok:
            raise ValueError(f"{contrast_name} shadow witness reference_arm or mode mismatch on {rid}")
        if _diverged(witness, rid):
            differing.append(rid)
            gains.append(100 - ds)
            unsuccessful += int(sr == 0)
        else:
            _check_complete_replay(witness, row, rid)
    n = len(reference_per_route)
    points = math.fsum(gains)
    return dict(contrast_name=contrast_name, n=n, D=differing, U_DS=points / n,
                U_SR=unsuccessful / n, ds_opportunity_points=points,
                unsuccessful_reference_routes=unsuccessful,
                pilot16_pass=points >= minimum_points and unsuccessful >= minimum_failures)
