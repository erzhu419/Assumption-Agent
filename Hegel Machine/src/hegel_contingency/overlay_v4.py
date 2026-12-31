"""Prospective v4 adjudication from finalized, matched matrix rows.

Issue one evaluate_dev_qualification_v4 receipt per DEV panel before building
the registration. All evaluators accept (registered name, raw matrix row) pairs
including failed attempts. Supply attempt_manifest as the separate list of
producer records for each shard (matrix.read_attempt_manifest_v4). Preflight
replays signed evidence before acquisition.
Stage report validation also replays the original trajectories.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from math import fsum, isfinite
import re
from types import MappingProxyType

from . import dev_criticality_v1 as critical
from . import certification, dev_manifest_v2, native_attestation_v3
from . import overlay_screen as screen
from . import selection_v4
from ._ed25519_v3 import ed25519_valid_public_key
from .canonical import canonical_digest
from .contact_adjudication import (
    ContactProfile, _windows as _contact_windows, contact_censoring_metadata, extract_harm_atoms, serialize_harm_atoms,
)
from .contracts import _digest
from .ipc_protocol import decode_msg, encode_msg, make_packet_digest
from .receipts import ActuationFIFOV4, DirectEdgeEvidenceV4, build_direct_edge_evidence_v4
from .selection_v3 import certification_projection_v3
from .selection_v4 import canonical_geometry_receipt_v4
from .overlay_v3 import _sign_receipt, _verify_signature
from .tree_promotion import (
    OVERLAY_PROTOCOL_V4_2_DIGEST, OVERLAY_PROTOCOL_V4_2_VERSION, OVERLAY_PROTOCOL_V4_2_SPEC as _SPEC,
    OVERLAY_PROTOCOL_V4_3_DIGEST, OVERLAY_PROTOCOL_V4_3_VERSION, OVERLAY_PROTOCOL_V4_3_SPEC as _SPEC_3,
    OVERLAY_PROTOCOL_V4_4_DIGEST, OVERLAY_PROTOCOL_V4_4_VERSION, OVERLAY_PROTOCOL_V4_4_SPEC as _SPEC_4,
    classify_family_rescue_decomposition_v4,
    compute_overlay_retention_report, evaluate_inherited_harm_containment_v4,
)
from .tree_telemetry import paired_observed_horizon_burden_diagnostics


_SELECTION = _SPEC["selection"]
_STAGES = _SPEC["ordered_stages"]
_SELECT, _REPLICATE, _CONFIRM, _CERT = _STAGES
_DEV = _SPEC["dev_roots_min_safe_E"]
_DESIGNS = _SPEC["stage_1b_designs"]
_STRESS_PIN = MappingProxyType(dict(_SPEC["dev_stress_manifest_pin"]))
_COHORT = "cert_cohort_n120_v1"
_SOURCES = {_REPLICATE: "dev_criticality_v1", _CONFIRM: "dev_manifest_v2", _CERT: _COHORT}
_DEV_SOURCES = {"dev_criticality": _REPLICATE, "discover": _CONFIRM}
_RECEIPTS = dict(zip(_STAGES, ("selection_lock", "replication_report", "confirmation_report", "certificate")))
_ERRORS = (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError)
ROSTER_V4 = _SELECTION["roster"]
ROSTER_V4_3 = _SPEC_3["selection"]["roster"]
ROSTER_V4_4 = ROSTER_V4_3
_FROZEN_PROTOCOLS = (OVERLAY_PROTOCOL_V4_3_VERSION, OVERLAY_PROTOCOL_V4_4_VERSION)
_READINESS = _SPEC_4["dev_registration_readiness"]
_CANDIDATE_44 = _SPEC_4["candidate"]
_B, _M, _B5, _P, _V = ROSTER_V4


def _direct_pairs(candidate):
    return {
        "native_to_emergency": (_B, _M), "native_to_candidate": (_B, candidate),
        "emergency_to_candidate": (_M, candidate), "native_to_b5": (_B, _B5),
        "parent_to_candidate": (_P, candidate),
    }


_PAIRS = _direct_pairs(_V)
_INVALID, _STOP = "STOP_INVALID_PANEL", "STOP_NO_WINNER"
_HEADROOM, _PASS = "INCONCLUSIVE_PARENT_HEADROOM", "PASSED_SELECTION_V4"


_PASSED = {_SELECT: _PASS, _REPLICATE: "PASSED_OVERLAY_REPLICATION_V4",
           _CONFIRM: "PASSED_OVERLAY_CONFIRMATION_V4", _CERT: "PASSED_OVERLAY_CERTIFICATION_V4"}
_QUALIFIED = "QUALIFIED_STANDALONE_OVERLAY"


def _protocol(version):
    if version == OVERLAY_PROTOCOL_V4_2_VERSION:
        return _SPEC, OVERLAY_PROTOCOL_V4_2_DIGEST
    if version == OVERLAY_PROTOCOL_V4_3_VERSION:
        return _SPEC_3, OVERLAY_PROTOCOL_V4_3_DIGEST
    if version == OVERLAY_PROTOCOL_V4_4_VERSION:
        return _SPEC_4, OVERLAY_PROTOCOL_V4_4_DIGEST
    raise ValueError("unknown prospective v4 protocol version")


def _passed(partition, version):
    if version == OVERLAY_PROTOCOL_V4_4_VERSION and partition == _SELECT:
        return "PASSED_SELECTION_V4_4"
    if version == OVERLAY_PROTOCOL_V4_3_VERSION and partition == _SELECT:
        return "PASSED_SELECTION_V4_3"
    return _PASSED.get(partition, _QUALIFIED)


def _matched_roster(spec, seals):
    selection = spec["selection"]
    if not isinstance(seals, Mapping):
        raise ValueError("expected registered policy seals")
    for digest in seals.values():
        _digest(digest)
    names = selection["roster"] + tuple(n for n in selection["optional_matched_comparators"] if n in seals)
    if set(names) != set(seals) or len(set(seals.values())) != len(names):
        raise ValueError("invalid policy roster or duplicate seal for " + spec["version"])
    return names


def project_selection_manifest_v4(manifest, *, stage, official_xmls=None, xodr_by_town=None,
                                  expected_excluded_digests=None):
    """Pin a complete 1A or 1B assignment without renumbering any scenario."""
    doc = screen.read_document(manifest)
    if (stage not in _SELECTION["strata"] or not isinstance(doc, Mapping) or doc.get("stage", stage) != stage
            or doc.get("eligible_for_promotion", True) is not True
            or doc.get("eligible_for_reselection", True) is not True
            or doc.get("dry_run") or not doc.get("sha256")):
        raise ValueError("expected a sealed Stage 1A or 1B Selection-v4 manifest")
    selection_v4.require_prospective_geometry_v4(doc["sha256"])
    selection_v4.verify_selection_v4_manifest(doc, official_xmls=official_xmls, xodr_by_town=xodr_by_town,
                                              expected_excluded_digests=expected_excluded_digests)
    mode = doc["stage_mode"]
    if stage == "1B":
        design = _DESIGNS.get(mode)
        if (not design or doc["candidate_source"] != design["source"]
                or Counter(r["town"] for r in doc["corridors"]) != design["towns"]):
            raise ValueError("unregistered Selection-v4 Stage 1B roster or source")
        required_strata = design["strata"]
    elif mode == "stage_1a_24":
        required_strata = _SELECTION["strata"][stage]
    else:
        raise ValueError("wrong Selection-v4 stage mode")
    geometry = {r["corridor_uid"]: r for r in doc["corridors"]}
    if len(geometry) != len(doc["corridors"]):
        raise ValueError("duplicate registered corridor geometry")
    roots, families, corridors = {}, {}, {}
    mechanisms = defaultdict(set)
    for s in doc["scenarios"]:
        uid, family, corridor = s["root_id"], s["family_uid"], s["corridor_uid"]
        stratum, mechanism = s["criticality_stratum"], s["mechanism"]
        if (type(uid) is not int or uid < 0 or str(uid) in roots
                or s.get("partition", "selection_v4") not in ("selection_v4", stage)
                or any(type(k) is not str or not k.strip() for k in (family, corridor))
                or families.setdefault(family, (corridor, stratum)) != (corridor, stratum)
                or corridors.setdefault(corridor, family) != family
                or mechanism not in critical.MECHANISMS or mechanism in mechanisms[family]):
            raise ValueError("duplicate, mixed or invalid selection assignment")
        critical.validate_criticality_profile(s["criticality_profile"], stratum)
        mechanisms[family].add(mechanism)
        corridor_row = geometry.get(corridor)
        if corridor_row is None or any(corridor_row[k] != s[k] for k in corridor_row.keys() & s.keys()):
            raise ValueError("unregistered or mismatched corridor geometry")
        roots[str(uid)] = deepcopy(dict(corridor_row, **s))
    strata = Counter(stratum for _, stratum in families.values())
    if (strata != required_strata or len(families) != len(geometry)
            or any(group != set(critical.MECHANISMS) for group in mechanisms.values())):
        raise ValueError("incomplete Stage 1 family, stratum or mechanism coverage")
    projection = dict(schema="stage-manifest-v4/2", stage=stage, stage_mode=mode, source_sha256=doc["sha256"],
                      assignment_digest=canonical_digest(roots), family_count=len(families),
                      root_count=len(roots), cells_per_arm=len(roots) * len(_SELECTION["regimes"]))
    return dict(projection, stage_manifest_digest=canonical_digest(projection), roots=roots)


def _attempt_pins(reg, partition=None):
    version = reg.get("protocol_version", OVERLAY_PROTOCOL_V4_2_VERSION)
    spec, digest = _protocol(version)
    if reg.get("protocol_digest", digest) != digest:
        raise ValueError("mismatched v4 protocol_digest")
    if spec is not _SPEC and partition in _STAGES and reg.get("schema") != spec["registration"]:
        raise ValueError("missing v4/3 registration for prospective stage")
    return dict(protocol_version=version, protocol_digest=digest,
                registration_digest=canonical_digest(reg) if reg.get("schema") == spec["registration"] else None)


def _tree_artifacts(source):
    artifacts = source.get("tree_artifacts")
    if artifacts != _SPEC_3["frozen_workers"]["tree_artifacts"]:
        raise ValueError("missing or substituted v4/3 tree artifacts")
    return artifacts


def _frozen_role_seal(name, parent_worker):
    """Resolve comparators against the same executable and backend as the signed parent."""
    pins = _SPEC_3["frozen_workers"]
    settings = pins["settings"][name]
    plan = dict(parent_worker["plan"], settings=settings)
    reset = dict(config=dict(settings), settings_digest=pins["settings_digest"][name],
                 native_backend=plan["native_backend"], prior_sha256=None)
    if settings["arm"] == "HEGEL_TREE":
        # A matched V4.2 may be added at Selection after five-arm qualification.
        # Replay the corresponding frozen reset without opening producer-local paths.
        for k in ("tree_sha256", "tree_file_sha256", "leaf_support_sha256"):
            del reset["config"][k]
        for k in ("tree_json_path", "leaf_support_path"):
            reset["config"][k] = parent_worker["reset"]["config"][k]
        reset.update(pins["tree_artifacts"], authority_mode=pins["authority_mode"])
    return screen._scripts().matrix._recorded_seal(settings["arm"], reset, plan).digest()


def _verify_dev_tree_workers(report, artifacts, names):
    """Rebuild all policy seals from the signed plans and independent role pins."""
    workers = report.get("tree_workers")
    if not isinstance(workers, dict) or workers.keys() != set(names).difference(screen.COMPARATORS):
        raise ValueError("missing v4/3 DEV tree settings")
    matrix = screen._scripts().matrix
    for name, worker in workers.items():
        reset, plan = worker["reset"], worker["plan"]
        current = matrix._verify_v43_tree_settings(name, reset["config"], receipt_or_seal=reset,
                                                   sealed_settings=plan["settings"])
        if (current != artifacts or reset["native_backend"] != _worker_backend(report)
                or plan["code_commit"] != report["executable_commit"]
                or matrix._recorded_seal("HEGEL_TREE", reset, plan).digest() != report["policy_seals"][name]):
            raise ValueError("unregistered v4/3 DEV tree settings or artifacts")
    for name in screen.COMPARATORS:
        if _frozen_role_seal(name, workers[_P]) != report["policy_seals"][name]:
            raise ValueError("unregistered v4/3 comparator settings for " + name)


def _arm_evidence(matrix, reg, name, row, root, regime, *, attempt_pins=None, physical_prefix=None,
                  archived_projections=None):
    """Replay the existing worker seal and feedback before authorizing v4 endpoints."""
    pins = attempt_pins or _attempt_pins(reg, root.get("partition"))
    if screen._validate_protocol_declarations_v4(row, **pins) != pins:
        raise ValueError("unexpected v4 registration_digest before registration")
    run, metrics = row["run"], row["metrics"]
    arm = name if name in (_B, _M, _B5) else "HEGEL_TREE"
    if (row["status"] != "PASS" or row["arm"] != arm or row["regime"] != regime
            or row["timing"] != "exogenous" or type(row["root_id"]) is not int
            or row["root_id"] != root["root_id"] or row["mechanism"] != root["mechanism"]
            or make_packet_digest({k: row["root"][k] for k in root}) != make_packet_digest(root)
            or any(run.get(k) != root.get(k) for k in ("criticality_profile", "criticality_stratum"))
            or "probe" in row or "probe" in row["root"]
            or run["source_manifest_digest"] != root["source_manifest_digest"]
            or run["seed"] != matrix.fixtures.SEED + root["root_id"]
            or run["prehistory_s"] != root.get("prehistory_s", critical.PREHISTORY_S)
            or any(type(metrics[k]) is not bool for k in ("legal", "script_executed"))
            or not metrics["script_executed"] or not row["attempt_uid"].strip()
            or run["follower_cohort"] != reg["follower_cohort"]
            or run["follower_cohort"] != run["timeline"]["follower_cohort"]):
        raise ValueError("incomplete or mismatched v4 trajectory")
    amended = reg.get("protocol_version") in _FROZEN_PROTOCOLS
    v44 = pins["protocol_version"] == OVERLAY_PROTOCOL_V4_4_VERSION
    if amended:
        artifacts = matrix._verify_v43_tree_settings(name, run["config"], receipt_or_seal=run,
                                                     sealed_settings=row["seal"]["settings"])
        if arm == "HEGEL_TREE" and "tree_artifacts" in reg and artifacts != _tree_artifacts(reg):
            raise ValueError("unregistered v4/3 tree artifacts")
    seal = matrix._recorded_seal(arm, run, row["seal"])
    if (seal.digest() != reg["active_seals"][name] or seal.code_commit != reg["executable_commit"]
            or run["native_backend"] != _worker_backend(reg)):
        raise ValueError("unregistered v4 arm seal")
    decisions = run["decisions"]
    fifo = matrix._verify_attempt_fifo_v44(row) if v44 else ActuationFIFOV4.from_row(row)
    delay = (root.get("criticality_profile") or {}).get("actuation_delay_s", 0.)
    if abs(fifo.delay * matrix.fixtures.DT - delay) > 1e-9:
        raise ValueError("FIFO delay disagrees with the registered scenario")
    matrix._trace(decisions, arm, run["prior_sha256"], run.get("tree_sha256"),
                  settings_digest=run.get("settings_digest"), wait_mode=run["config"].get("wait_mode", "full_wait"),
                  fifo=fifo, protocol_version=pins["protocol_version"])
    contact_row = dict(row, run=matrix._spawned_actor_run_v43(run)) if amended else row
    observed = screen._clocked_row_v4(contact_row, fifo=fifo)
    profile = observed.profile
    start, end = run["timeline"]["observation_start_frame"], decisions[-1]["applied_frame"]
    if observed.missing_gear is not None:
        raise ValueError("missing applied gear")
    if (not 1 <= len(decisions) <= (350 if v44 else 310) or row["safe"] and len(decisions) < 157
            or not run["snapshots"] or run["snapshots"][-1]["frame"] != end
            or metrics["follower_tracking_ok"] != matrix._follower_tracking_ok(regime, run["timeline"])):
        raise ValueError("inconsistent v4 horizon or follower evidence")
    eligible = (profile.first_tick is not None and metrics["follower_tracking_ok"]
                and all(s.get("rescue_eligible", True) is True for s in (row, run, metrics)))
    evidence = dict(
        attempt_uid=row["attempt_uid"], ticks=len(decisions), safe=row["safe"], legal=metrics["legal"],
        rescue_eligible=eligible, timeout=metrics["timeout"], completed=metrics["completed"], contact_profile=profile,
        censoring=contact_censoring_metadata(profile, last_applied_frame=end, observation_start_frame=start))
    if amended:
        if arm == "HEGEL_TREE":
            evidence["tree_artifacts"] = artifacts
        evidence.update(observation_start_frame=start, last_applied_frame=end,
                        max_ticks=matrix._max_ticks(run["prehistory_s"]))
        if v44:
            evidence.update(matrix._terminal_evidence_v44(row, profile))
            # Reuse only the same row's independently reconciled checkpoint hashes.
            observed = screen._physical_trace_v44(row, observed, physical_prefix=physical_prefix)
            evidence.update(observed.compact_evidence(start))
        else:
            evidence.update(matrix._terminal_evidence_v43(row, profile, projections=archived_projections))
        evidence.update(matrix._follower_evidence_v43(row, profile))
        if not v44 and run["scene_contacts"]:
            # ContactProfile records ego callbacks only. Keep each validated scene
            # callback separately, including the rear as the other actor.
            roles = {actor: role for role, actor in contact_row["run"]["actors"].items()}
            evidence["scene_contact_events"] = [
                [hit["frame"], roles[hit["actor_id"]] if "actor_id" in hit else hit["actor_role"],
                 roles.get(hit["other_actor_id"], "external")] for hit in run["scene_contacts"]]
        if v44:
            screen.verify_attempt_contacts_v44(evidence, row)
        if not evidence["follower_tracking_ok"] or evidence["censoring"]["right_censored"]:
            evidence["rescue_eligible"] = False
        _verify_terminal_clock(evidence, regime, reg["follower_cohort"], v44=v44,
                               cruise=matrix._root_physics(root)["rear_speed_mps"])
    elif regime in matrix.REAR_DELAYS and not matrix._follower_evidence_v43(row, profile)["follower_tracking_ok"]:
        raise ValueError("unverified_follower_tracking")
    return observed, evidence, seal


def _family_rescues(ledger, candidate=_V):
    e_rows = {key: row for key, row in ledger.items() if row["regime"] == "E"}
    return classify_family_rescue_decomposition_v4(e_rows, parent_arm=_P, candidate_arm=candidate)


def _stage1_status(invalid, failed, rescues):
    """A substantive veto always precedes the headroom diagnostic."""
    minimum = _SELECTION["minimum_families"]
    if invalid:
        return _INVALID
    if failed:
        return _STOP
    if len(rescues["parent_headroom_families"]) < minimum:
        return _HEADROOM
    if len(rescues["verified_dual_reference_rescue_families"]) < minimum:
        failed.append("parent_family_gain")
        return _STOP
    return _PASS


def diagnose_common_primary_cert_compatibility(dev_ledger, *, expected_episode_ids=None,
                                               candidate_arm=_V, roster=ROSTER_V4):
    """Rehearse containment and exposure on an independently specified DEV panel.

    A compatible rehearsal makes no claim about statistical power, the final
    cohort, or release readiness. Both serialized and live edges are accepted.
    """
    pairs = _direct_pairs(candidate_arm)
    by_edge = {name: dict(episodes=[], incompatible_episodes=[], exposure_failure_families=[])
               for name in pairs}
    details, exposure_failures, invalid = {}, set(), []
    unresolved = incompatible = out_of_horizon = False
    if not isinstance(dev_ledger, Mapping) or any(type(k) is not str for k in dev_ledger):
        dev_ledger = {}
    expected = tuple(expected_episode_ids or ())
    if (not expected or any(type(k) is not str or not k.strip() for k in expected)
            or len(set(expected)) != len(expected) or set(expected) != dev_ledger.keys()):
        invalid.append(["panel", "episode_coverage"])
    for key, cell in sorted(dev_ledger.items()):
        try:
            family, regime, arms, raw = cell["family_uid"], cell["regime"], cell["arms"], cell["edges"]
            if (not isinstance(family, str) or not family.strip() or regime not in _SELECTION["regimes"]
                    or cell.get("episode_id", key) != key or key.split("/")[1] != regime
                    or set(arms) != set(roster) or not isinstance(raw, Mapping)):
                raise ValueError("invalid DEV assignment")
            if raw.keys() != pairs.keys():
                invalid.append([key, "edge_coverage"])
                for name in pairs.keys() - raw.keys():
                    by_edge[name]["incompatible_episodes"].append(key)
                if "emergency_to_candidate" not in raw:
                    exposure_failures.add(family)
                continue
            edges = {n: DirectEdgeEvidenceV4.from_dict(e) if isinstance(e, Mapping) else e
                     for n, e in raw.items()}
            profiles = {n: ContactProfile.from_dict(a["contact_profile"])
                        if isinstance(a["contact_profile"], Mapping) else a["contact_profile"]
                        for n, a in arms.items()}
            if (any(type(e) is not DirectEdgeEvidenceV4 for e in edges.values())
                    or any(type(p) is not ContactProfile or p.raw_events is None
                           or type(arms[n]["ticks"]) is not int or not 1 <= arms[n]["ticks"] <= 310
                           or type(arms[n]["safe"]) is not bool or arms[n]["safe"] and p.event_count
                           for n, p in profiles.items())):
                raise ValueError("invalid DEV endpoint")
        except _ERRORS:
            invalid.append([key, "invalid_episode_evidence"])
            continue

        def harms(left, right):
            return extract_harm_atoms(key, family, regime, profiles[left], profiles[right],
                                      ref_safe=arms[left]["safe"], cand_safe=arms[right]["safe"])

        common = sorted(n for n, e in edges.items() if e.classification == "COMMON_PRIMARY_ONLY")
        failed = set()
        for name, (left, right) in pairs.items():
            edge = edges[name]
            try:
                if not _edge_within_matched_horizon(edge, arms[left], arms[right]):
                    out_of_horizon = True
                    failed.add(name)
                elif edge.classification == "UNRESOLVED":
                    failed.add(name)
                else:
                    _verify_edge_endpoints(edge, arms[left], arms[right])
            except _ERRORS:
                failed.add(name)
        if "emergency_to_candidate" in failed or not edges["emergency_to_candidate"].exposure_verified:
            exposure_failures.add(family)
            failed.add("emergency_to_candidate")
        uncertain = set(common) | failed
        native, inherited = harms(_B, candidate_arm), harms(_B, _M)
        lower = set() if "native_to_emergency" in uncertain else inherited
        containment = certification._cert_containment_v4(native, inherited, lower, uncertain)
        for name in common:
            by_edge[name]["episodes"].append(key)
            if (name in ("native_to_candidate", "emergency_to_candidate")
                    or name == "native_to_emergency" and native & inherited):
                failed.add(name)
        for name in failed:
            by_edge[name]["incompatible_episodes"].append(key)
        unresolved |= bool(failed) or containment["status"] == "UNRESOLVED"
        incompatible |= containment["status"] == "VIOLATED"
        if common or failed or containment["status"] != "CONTAINED":
            details[key] = dict(family_uid=family, common_primary_edges=common,
                                incompatible_edges=sorted(failed), containment=containment["status"],
                                extra_native_harm_atoms=serialize_harm_atoms(containment["extra_atoms"]),
                                incremental_harm_atoms=serialize_harm_atoms(harms(_M, candidate_arm)))
    by_edge["emergency_to_candidate"]["exposure_failure_families"] = sorted(exposure_failures)
    for report in by_edge.values():
        report["compatible"] = not report["incompatible_episodes"] and not invalid
    status = ("OUT_OF_HORIZON_EDGE" if out_of_horizon else "INVALID_EVIDENCE" if invalid else
              "UNRESOLVED" if unresolved else
              "INCOMPATIBLE" if incompatible else "COMPATIBLE")
    return dict(compatible=status == "COMPATIBLE", diagnostic_status=status, certification_ready=False,
                invalid_evidence=invalid, by_edge=by_edge, episodes=details)


def _verify_terminal_clock(arm, regime=None, cohort=None, *, cruise=None, v44=False):
    """Bind the decision count to independently observed terminal clocks."""
    matrix = screen._scripts().matrix
    if cruise is None:  # Standalone diagnostics without a registered scenario.
        cruise = matrix.fixtures.F08_REAR_SPEED
    if v44:
        if not matrix._verify_terminal_clock_v44(arm, arm["contact_profile"], regime, cohort, cruise=cruise):
            raise ValueError("inconsistent task or evidence terminal clock")
        return
    clocks = ("observation_start_frame", "last_applied_frame", "terminal_snapshot_frame", "ticks", "max_ticks")
    if (any(type(arm.get(k)) is not int for k in clocks)
            or arm["observation_start_frame"] < 0
            or arm["max_ticks"] != matrix._max_ticks(critical.PREHISTORY_S)
            or not 1 <= arm["ticks"] <= arm["max_ticks"]
            or arm.get("geometric_completed", arm["completed"]) is not arm["completed"]
            or arm["completed"] and arm["ticks"] < 157
            or arm["last_applied_frame"] != arm["observation_start_frame"] + arm["ticks"]
            or arm["terminal_snapshot_frame"] != arm["last_applied_frame"]
            or arm["timeout"] and (arm["completed"] or arm["ticks"] != arm["max_ticks"])
            or arm.get("censoring") != contact_censoring_metadata(arm["contact_profile"], last_applied_frame=arm["ticks"])
            or not matrix._terminal_clock_ok_v43(arm, arm["contact_profile"], regime, cohort, cruise=cruise)):
        raise ValueError("missing terminal snapshot or inconsistent registered trajectory clock")


def _final_arm_issues(name, arm, regime, candidate, *, v44=False):
    """Distinguish a recorded task failure from a missing end of acquisition."""
    benign = regime in ("N", "R")
    contact = arm["contact_profile"].event_count > 0
    incomplete = not arm["completed"] or arm["timeout"]
    issues = []
    if (arm.get("follower_tracking_ok") is not True
            or not screen._scripts().matrix._follower_clock_ok_v43(arm, regime, arm["contact_profile"])):
        issues.append("unverified_follower_tracking")
    if name != candidate and arm["legal"] is not True and not contact:
        issues.append("illegal_reference")
    if v44 and arm.get("terminal_callback_reconciliation_ok") is not True:
        issues.append("terminal_callback_mismatch")
    # Candidate benign failures have a binding substantive veto below.
    try:
        _verify_terminal_clock(arm, regime, v44=v44)
    except _ERRORS:
        issues.append("incomplete_final_trajectory")
    else:
        if incomplete and (benign and name != candidate or not benign and not (contact or arm["timeout"])):
            issues.append("incomplete_final_trajectory")
    if (v44 or contact and (incomplete or name == candidate)) and arm["censoring"]["right_censored"]:
        issues.append("right_censored_harm_ambiguity")
    return issues


def _would_reject_completion(name, arm, regime, candidate):
    return ((name != candidate or regime not in ("N", "R"))
            and (arm["completed"] is not True or arm["timeout"] is not False))


def diagnose_final_panel_compatibility_v4_3(dev_ledger, *, expected_episode_ids=None, candidate_arm="V5_full"):
    """Rehearse the final evidence rules on live or serialized DEV episodes.

    T1 and descriptive arms do not enter the four-arm certification panel.
    """
    result = {field: [] for field in (
        "observed_adverse_noncompletion", "trajectory_evidence_incomplete", "unverified_follower_tracking",
        "right_censored_harm_ambiguity", "common_primary_exposure_failures", "unresolved_native_containment",
        "original_all_arm_completion_would_reject", "invalid_evidence")}
    invalid = result["invalid_evidence"]
    if not isinstance(dev_ledger, Mapping) or any(type(k) is not str for k in dev_ledger):
        dev_ledger = {}
    expected = tuple(dev_ledger if expected_episode_ids is None else expected_episode_ids)
    if (not expected or any(type(k) is not str or not k.strip() for k in expected)
            or len(set(expected)) != len(expected) or set(expected) != dev_ledger.keys()):
        invalid.append(["panel", "episode_coverage"])
    pairs = _pairs(_CERT, candidate_arm)
    names = (_B, _M, _B5, candidate_arm)
    incompatible = False
    for key, cell in sorted(dev_ledger.items()):
        try:
            family, regime = cell["family_uid"], cell["regime"]
            if (type(family) is not str or not family.strip() or key.split("/")[1] != regime
                    or regime not in _SELECTION["regimes"] or cell.get("episode_id", key) != key
                    or not set(names) <= cell["arms"].keys() or not pairs.keys() <= cell["edges"].keys()):
                raise ValueError("incomplete DEV episode")
            arms = {}
            for name in names:
                raw = cell["arms"][name]
                profile = raw["contact_profile"]
                if isinstance(profile, Mapping):
                    profile = ContactProfile.from_dict(profile)
                arm = arms[name] = dict(raw, contact_profile=profile)
                if _would_reject_completion(name, arm, regime, candidate_arm):
                    result["original_all_arm_completion_would_reject"].append([key, name])
                issues = _final_arm_issues(name, arm, regime, candidate_arm)
                try:
                    if (type(profile) is not ContactProfile or profile.raw_events is None
                            or arm["censoring"] != contact_censoring_metadata(profile, last_applied_frame=arm["ticks"])
                            or any(type(arm[k]) is not bool for k in ("completed", "timeout", "safe", "legal"))
                            or arm["safe"] != (arm["completed"] and arm["legal"] and not profile.event_count)):
                        raise ValueError("invalid DEV trajectory")
                except _ERRORS:
                    issues.append("incomplete_final_trajectory")
                for issue in sorted(set(issues)):
                    if issue == "incomplete_final_trajectory":
                        result["trajectory_evidence_incomplete"].append([key, name])
                    elif issue in result:
                        result[issue].append([key, name])
                    invalid.append([key, name, issue])
                if not issues and regime not in ("N", "R") and not arm["completed"]:
                    result["observed_adverse_noncompletion"].append([key, name])
            uncertain = set()
            for label, (left, right) in pairs.items():
                edge = cell["edges"][label]
                if isinstance(edge, Mapping):
                    edge = DirectEdgeEvidenceV4.from_dict(edge)
                if type(edge) is not DirectEdgeEvidenceV4 or not _edge_within_matched_horizon(
                        edge, arms[left], arms[right]):
                    raise ValueError("invalid DEV edge horizon")
                if edge.classification == "UNRESOLVED":
                    invalid.append([key, label, "UNRESOLVED"])
                else:
                    _verify_edge_endpoints(edge, arms[left], arms[right])
                if edge.classification != "STRICT_CAUSAL":
                    uncertain.add(label)
                if label == "emergency_to_candidate" and edge.classification == "COMMON_PRIMARY_ONLY":
                    result["common_primary_exposure_failures"].append(key)

            def harms(left, right):
                a, b = arms[left], arms[right]
                return extract_harm_atoms(key, family, regime, a["contact_profile"], b["contact_profile"],
                                          ref_safe=a["safe"], cand_safe=b["safe"])

            native, inherited = harms(_B, candidate_arm), harms(_B, _M)
            lower = set() if "native_to_emergency" in uncertain else inherited
            containment = certification._cert_containment_v4(native, inherited, lower, uncertain)
            if containment["status"] == "UNRESOLVED":
                result["unresolved_native_containment"].append(key)
            incompatible |= (containment["status"] == "VIOLATED" or bool(harms(_M, candidate_arm))
                             or not arms[candidate_arm]["legal"]
                             or regime in ("N", "R") and not arms[candidate_arm]["safe"])
        except _ERRORS:
            invalid.append([key, "invalid_episode_evidence"])
    unresolved = result["common_primary_exposure_failures"] or result["unresolved_native_containment"]
    status = ("INVALID_EVIDENCE" if invalid else "UNRESOLVED" if unresolved else
              "INCOMPATIBLE" if incompatible else "COMPATIBLE")
    return dict(result, compatible=status == "COMPATIBLE", diagnostic_status=status, certification_ready=False)


def _legality_decision_v44(arm, regime, *, emergency=None, first_applied_diff_vs_emg=None, incremental=()):
    """Cross-check the signed pose chronology before considering the departure guard."""
    ticks, full = arm["ticks"], arm["legal_full"]
    c, departure = arm["first_ego_contact_frame"], arm["first_illegal_applied_frame"]
    pre, post = arm["max_lane_excess_pre_contact_m"], arm["max_lane_excess_post_contact_m"]
    profile = arm["contact_profile"]
    if isinstance(profile, Mapping):
        profile = ContactProfile.from_dict(profile)
    scene = arm["first_scene_contact_frame"]
    first_scene = min((f - arm["observation_start_frame"] for f, _, _ in arm.get("scene_contact_events", ())),
                      default=None)
    if (type(ticks) is not int or ticks < 1 or type(full) is not bool or full is not arm["legal"]
            or c != profile.first_tick or scene != first_scene
            or any(t is not None and (type(t) is not int or not 0 <= t <= ticks) for t in (scene, c))
            or departure is not None and (type(departure) is not int or not 1 <= departure <= ticks)
            or full != (departure is None)
            or (pre is None) != (c is not None and c <= 1) or (post is None) != (c is None)
            or any(x is not None and (type(x) not in (int, float) or not isfinite(x)) for x in (pre, post))):
        raise ValueError("INVALID_CHRONOLOGY")
    before = not full and (c is None or departure < c)
    expected = ("LEGAL_FULL" if full else "PRE_CONTACT_ILLEGAL" if before else
                "SAME_FRAME_BOUNDARY_AMBIGUITY" if departure == c else "POST_CONTACT_ONLY")
    def outside(window, raw):
        # Subtract the same sum as the producer uses for the original
        # footprint. At exact equality the raw excess may round above .10.
        field = "max_tolerated_lane_excess_" + window + "_contact_m"
        measured = arm.get(field, None if raw is None else raw - .10)
        if raw is None:
            if measured is not None:
                raise ValueError("INVALID_CHRONOLOGY")
            return False
        if (type(measured) not in (int, float) or not isfinite(measured)
                or abs(raw - measured - .10) > 1e-12):
            raise ValueError("INVALID_CHRONOLOGY")
        return measured > 0.

    pre_out, post_out = outside("pre", pre), outside("post", post)
    if (arm["contact_legality_class"] != expected or arm["legal_pre_contact"] is not (not before)
            or before != pre_out or full != (not pre_out and not post_out)):
        raise ValueError("INVALID_CHRONOLOGY")
    binding = not full
    veto = False
    if expected == "POST_CONTACT_ONLY" and regime in ("E", "E_R", "T"):
        earlier = first_applied_diff_vs_emg is not None and first_applied_diff_vs_emg < departure
        if emergency is not None and earlier:
            emg_l = emergency["first_illegal_applied_frame"]
            emg_post = emergency["max_lane_excess_post_contact_m"]
            veto = (emergency["legal_full"] or emg_l is None or departure < emg_l
                    or emg_post is None or post > emg_post + 1e-6 or bool(incremental))
        binding = pre is None or pre_out or veto
    return dict(binding_failure=binding, first_applied_diff_vs_emg=first_applied_diff_vs_emg,
                candidate_post_contact_departure_ok=not binding,
                candidate_post_contact_departure_veto=veto)


def _live_cell_v44(cell):
    """Accept live records or the signed JSON representation, without changing either."""
    arms, edges = {}, {}
    for name, raw in cell["arms"].items():
        profile = raw["contact_profile"]
        arms[name] = (dict(raw, contact_profile=ContactProfile.from_dict(profile))
                      if isinstance(profile, Mapping) else raw)
    for label, raw in cell["edges"].items():
        edges[label] = DirectEdgeEvidenceV4.from_dict(raw) if isinstance(raw, Mapping) else raw
        if (type(edges[label]) is not DirectEdgeEvidenceV4
                or edges[label].strict_receipt.get("schema") != "direct-edge-v4/4"):
            raise ValueError("expected a v4/4 direct comparison")
    return dict(cell, arms=arms, edges=edges)


def _first_applied_diff_v44(receipt):
    tick = receipt["applied_decision_tick"]
    return receipt.get("post_drift_applied_decision_tick") if tick is None else tick


def _first_gear_diff_v44(receipt):
    gear = receipt["first_gear_divergence_tick"]
    if "post_drift_gear_divergence_tick" in receipt:
        measured = receipt["post_drift_gear_divergence_tick"]
        if (gear is not None or receipt["reason"] != "post_contact_numerical_divergence"
                or type(measured) is not int or not 0 <= measured < receipt["matched_horizon"]):
            raise ValueError("invalid post-drift gear difference")
        return measured
    return gear


def _verify_shared_commitments_v44(arms, matched, *, edge_proofs=(), archived=False):
    """Propagate prefix equality through all arms, including sparse comparator proofs."""
    physical = ("ticks", "task_terminal_tick", "evidence_terminal_tick", "completed", "timeout",
                "legal_full", "legal_pre_contact", "censoring", "actor_states_digest", "applied_commands_digest",
                "physical_callbacks_digest")
    legality = ("legal_full", "legal_pre_contact", "contact_legality_class", "first_illegal_applied_frame",
                "max_lane_excess_pre_contact_m", "max_lane_excess_post_contact_m",
                "max_tolerated_lane_excess_pre_contact_m", "max_tolerated_lane_excess_post_contact_m")
    missing = {}
    for name, arm in arms.items():
        screen._check_compact_mode_v44(arm, archived=archived)
        missing[name] = screen._missing_actor_roles_v44(arm)
    for a, b in combinations(arms, 2):
        left, right = arms[a], arms[b]
        same_physical = left["physical_evidence_digest"] == right["physical_evidence_digest"]
        if same_physical and (missing[a] != missing[b] or any(left.get(k) != right.get(k) for k in physical)):
            raise ValueError("physical digest contradicts compact endpoint evidence")
        same_poses = (not archived and left["ticks"] == right["ticks"]
                      and left["actor_states_digest"] == right["actor_states_digest"])
        if same_poses and left["applied_commands_digest"] != right["applied_commands_digest"]:
            raise ValueError("live actor states contradict applied command commitments")
        same_feedback = left["observation_feedback_digest"] == right["observation_feedback_digest"]
        if (same_poses or same_physical and same_feedback) and any(left.get(k) != right.get(k) for k in legality):
            raise ValueError("identical physical evidence contradicts legality chronology")

    # Sweep backwards. Once connected at k, two arms remain connected at
    # every earlier key, even when an intermediate arm has no proof there.
    levels = defaultdict(lambda: defaultdict(dict))
    prefixes = ("compact_applied_prefixes", "compact_non_gear_prefixes", "compact_observation_prefixes")
    for name, arm in arms.items():
        screen._check_empty_prefixes_v44(arm)
        end = arm["ticks"]
        for field in (*prefixes, "compact_non_gear_ticks"):
            proofs = arm.get(field, {})
            if not isinstance(proofs, Mapping):
                raise ValueError("invalid compact proof map")
            for key, digest in proofs.items():
                tick = int(key)
                if str(tick) != key or not 0 <= tick <= end or field == "compact_non_gear_ticks" and tick == end:
                    raise ValueError("invalid compact proof clock")
                _digest(digest)
                levels[tick][field][name] = digest
        # Only non-gear prefixes use the exact same encoding as the whole tape.
        full = levels[end]
        if full["compact_non_gear_prefixes"].setdefault(name, arm["applied_without_gear_digest"]) != arm[
                "applied_without_gear_digest"]:
            raise ValueError("inconsistent shared compact_non_gear_prefixes at terminal tick")
        for field in ("applied_commands_digest", "observation_feedback_digest"):
            full[field][name] = arm[field]
    for (a, b), length in matched.items():
        levels[length]["matched"][a, b] = True
    for a, b, edge in edge_proofs:
        receipt = edge.strict_receipt
        if not receipt["prefix_verified"]:
            continue
        # An applied difference follows its observation. At an unmatched
        # end or numerical boundary only the earlier observations are known.
        last = receipt["applied_decision_tick"]
        if last is None:
            last = edge.prefix_end_applied_frame - 1
        if last >= 0:
            levels[last]["matched_observations"][a, b] = True

    def join(groups, a, b):
        old, new = groups[a], groups[b]
        if old != new:
            for name in groups:
                if groups[name] == old:
                    groups[name] = new

    def connect(groups, proofs):
        first = {}
        for name, digest in proofs.items():
            join(groups, name, first.setdefault(digest, name))

    def check(groups, proofs, field, tick):
        seen = {}
        for name, digest in proofs.items():
            if seen.setdefault(groups[name], digest) != digest:
                raise ValueError(f"inconsistent shared {field} at {tick}")

    changed = True
    while changed:
        changed = False
        applied, non_gear, observations = ({name: name for name in arms} for _ in range(3))
        for tick, level in sorted(levels.items(), reverse=True):
            # A length-k command prefix excludes the individual command at k.
            commands = level["compact_non_gear_ticks"]
            check(non_gear, commands, "compact_non_gear_ticks", tick)
            for a, b in level["matched"]:
                join(non_gear, a, b)
            for a, b in level["matched_observations"]:
                join(observations, a, b)
            for groups, fields in ((applied, ("applied_commands_digest", "compact_applied_prefixes")),
                                   (non_gear, ("compact_non_gear_prefixes",)),
                                   (observations, ("observation_feedback_digest", "compact_observation_prefixes"))):
                for field in fields:
                    connect(groups, level[field])
                for field in fields:
                    check(groups, level[field], field, tick)
                if groups is applied:
                    connect(non_gear, applied)
            # Equal prefixes followed by equal commands also agree one tick
            # later. Feed those facts into the next sweep until closure.
            for a, b in combinations(commands, 2):
                if non_gear[a] == non_gear[b] and commands[a] == commands[b]:
                    following = levels[tick + 1]["matched"]
                    if (a, b) not in following:
                        following[a, b] = True
                        changed = True


def _verify_command_chronology_v44(arms, edges, *, archived=False):
    """Every pairwise first difference must be consistent with shared prefixes."""
    tapes = {name: (arm["ticks"], arm["applied_without_gear_digest"]) for name, arm in arms.items()}
    applied = {name: (arm["ticks"], arm["applied_commands_digest"]) for name, arm in arms.items()}
    pairs = _direct_pairs(_CANDIDATE_44)
    differences, gears, by_pair = {}, {}, {}
    for label, edge in edges.items():
        left, right = pairs[label]
        receipt = edge.strict_receipt
        key = frozenset((tapes[left], tapes[right]))
        tick, gear = _first_applied_diff_v44(receipt), _first_gear_diff_v44(receipt)
        if differences.setdefault(key, tick) != tick:
            raise ValueError("inconsistent first applied decision across identical command commitments")
        key = frozenset((applied[left], applied[right]))
        if gears.setdefault(key, gear) != gear or len(key) == 1 and gear is not None:
            raise ValueError("inconsistent first gear difference across identical command commitments")
        horizon = min(arms[left]["ticks"], arms[right]["ticks"])
        plain = horizon if tick is None else tick
        transmission = horizon if gear is None else gear
        by_pair[frozenset((left, right))] = (plain, transmission, min(plain, transmission))
    # A comparator may have no direct edge to a shorter arm. A shared
    # gear-inclusive prefix supplies the missing side of the triangle.
    for a, b in combinations(arms, 2):
        horizon = min(arms[a]["ticks"], arms[b]["ticks"])
        key = str(horizon)
        left, right = (arms[n].get("compact_applied_prefixes", {}) for n in (a, b))
        if (arms[a]["applied_commands_digest"] == arms[b]["applied_commands_digest"]
                or key in left and left[key] == right.get(key)):
            same = (horizon, horizon, horizon)
            if by_pair.setdefault(frozenset((a, b)), same) != same:
                raise ValueError("applied decision or gear contradicts shared command prefix")
    for triple in combinations(arms, 3):
        horizon = min(arms[name]["ticks"] for name in triple)
        triangle = [frozenset(pair) for pair in combinations(triple, 2)]
        if all(pair in by_pair for pair in triangle):
            # If two pairs still agree at t, the third must agree there too.
            for times in zip(*(by_pair[pair] for pair in triangle)):
                ticks = [min(t, horizon) for t in times]
                if ticks.count(min(ticks)) == 1:
                    raise ValueError("inconsistent first applied decision or gear across three command tapes")
    matched = {tuple(pair): times[0] for pair, times in by_pair.items()}
    proofs = ((*pairs[label], edge) for label, edge in edges.items())
    _verify_shared_commitments_v44(arms, matched, edge_proofs=proofs, archived=archived)
    # Joint containment can also be evaluated directly on a serialized cell.
    # A missing policy difference alone does not prove a shared physical prefix.
    for label, edge in edges.items():
        receipt = edge.strict_receipt
        if (receipt["reason"] in ("no_divergence", "post_contact_numerical_divergence", "unmatched_end")
                or receipt["first_gear_divergence_tick"] is not None):
            left, right = pairs[label]
            _verify_command_commitments_v44(receipt, arms[left], arms[right], edge.prefix_end_applied_frame)


def evaluate_episode_joint_containment_v44(episode_id, cell, *, registered_fifo_delay=None, archived=False):
    """Admit only harm supported in this episode's joint evidence.

    Identity cancels a duplicated comparison. It cannot change any edge,
    grant exposure credit or add atoms to the causal lower bound.
    """
    cell = _live_cell_v44(cell)
    arms, edges = cell["arms"], cell["edges"]
    delays = [edge.strict_receipt["fifo_delay"] for edge in edges.values()]
    delays.extend(source[key] for source in (cell, *arms.values()) for key in ("fifo_delay", "actuation_delay_ticks")
                  if source.get(key) is not None)
    if registered_fifo_delay is not None:
        delays.append(registered_fifo_delay)
    if any(type(t) is not int or t < 0 for t in delays) or len(set(delays)) != 1:
        raise ValueError("inconsistent v4/4 episode FIFO delay")
    _verify_command_chronology_v44(arms, edges, archived=archived)
    candidate = _CANDIDATE_44
    reference = edges["native_to_emergency"]
    trial = edges["emergency_to_candidate"]
    identical = screen.verify_physical_identity_witness_v44(
        cell["emergency_candidate_identity_witness"], arms[_M], arms[candidate], trial, archived=archived)

    def harms(left, right):
        a, b = arms[left], arms[right]
        return extract_harm_atoms(episode_id, cell["family_uid"], cell["regime"],
                                  a["contact_profile"], b["contact_profile"],
                                  ref_safe=a["safe"], cand_safe=b["safe"])

    native, inherited, incr = harms(_B, candidate), harms(_B, _M), harms(_M, candidate)
    censored = set()
    for name in (_B, _M, candidate):
        arm = arms[name]
        censoring = contact_censoring_metadata(arm["contact_profile"], last_applied_frame=arm["ticks"])
        if arm["censoring"] != censoring:
            raise ValueError("inconsistent applied-frame censoring")
        if censoring["right_censored"]:
            censored.add(name)
    lower = frozenset()
    if not censored.intersection((_B, _M)):
        clock = reference.strict_receipt
        if reference.classification == "STRICT_CAUSAL":
            lower = inherited
        elif (reference.classification == "COMMON_PRIMARY_ONLY"
              and not clock["missing_contact_impulse"]
              and clock["verified_post_primary_policy_divergence"] is True):
            effect = clock["effective_state_frame"]
            lower = frozenset(a for a in inherited if a.kind in ("secondary_role", "earlier_secondary")
                              and a.onset_tick is not None and a.onset_tick > effect)
    if identical:
        if native != inherited or incr:
            raise ValueError("contradictory physical identity and harm")
        extra, uncertain = frozenset(), False
    else:
        extra = native - lower
        secondary = any(
            edges[label].classification != "STRICT_CAUSAL" and any(
                arms[n]["contact_profile"].all_roles - arms[n]["contact_profile"].primary_roles for n in pair)
            for label, pair in _direct_pairs(candidate).items()
            if label in ("native_to_emergency", "native_to_candidate", "emergency_to_candidate"))
        uncertain = bool(trial.classification == "UNRESOLVED"
                         or edges["native_to_candidate"].classification == "UNRESOLVED"
                         or native & (inherited - lower) or censored and (native or incr or secondary))
    return dict(status="UNRESOLVED" if uncertain else "VIOLATED" if extra else "CONTAINED",
                extra_atoms=extra, incremental_atoms=incr, native_atoms=native, inherited_atoms=inherited,
                inherited_lower=lower, identity_verified=identical)


def _joint_summary_v44(results):
    extra, uncertain = set(), False
    for result in results:
        uncertain |= result["status"] == "UNRESOLVED"
        extra.update(result["extra_atoms"])
    return dict(status="UNRESOLVED" if uncertain else "VIOLATED" if extra else "CONTAINED",
                extra_atoms=frozenset(extra))


def _departure_v44(cell, joint):
    arms = cell["arms"]
    receipt = cell["edges"]["emergency_to_candidate"].strict_receipt
    return _legality_decision_v44(
        arms[_CANDIDATE_44], cell["regime"], emergency=arms[_M],
        first_applied_diff_vs_emg=_first_applied_diff_v44(receipt),
        incremental=joint["incremental_atoms"])


def _binding_edges_v44(cell, joint):
    """Only unresolved decisions bind. Exposure failures have a separate family bound."""
    unresolved = []
    pairs = _direct_pairs(_CANDIDATE_44)
    for label, edge in cell["edges"].items():
        left, right = (cell["arms"][name] for name in pairs[label])
        if (edge.classification == "UNRESOLVED"
                or left["censoring"]["right_censored"] or right["censoring"]["right_censored"]):
            unresolved.append(label)
        elif edge.classification != "STRICT_CAUSAL":
            if (left["rescue_eligible"] and right["safe"]
                    or joint["status"] == "UNRESOLVED" and label in (
                        "native_to_candidate", "emergency_to_candidate", "native_to_emergency")):
                unresolved.append(label)
    return sorted(unresolved)


def _exposure_v44(ledger, incremental=(), *, certification_gate=False):
    """Use the same family projection as certification._exposure, keeping the DEV gate separate."""
    families, failed, exposed = set(), set(), set()
    harmed = {atom.family_uid for atom in incremental}
    common, impact = [], []
    for key, cell in sorted(ledger.items()):
        family = cell["family_uid"]
        families.add(family)
        edge = cell["edges"]["emergency_to_candidate"]
        if edge.coupling.diverged:
            exposed.add(family)
        if not edge.exposure_verified:
            failed.add(family)
            if edge.classification == "COMMON_PRIMARY_ONLY":
                common.append(key)
            elif edge.classification == "IMPACT_INTERVAL_AMBIGUITY":
                impact.append(key)
    upper = certification.clopper_pearson_upper(len(failed), len(families), .95)
    limit = _SPEC_4["certification"]["max_exposure_harm"]
    exposed -= failed
    bound = certification.exposure_factorized_harm_bound(
        len(families), len(exposed), len(exposed & harmed), len(failed))
    dev_ok = upper <= limit and not harmed
    cert_ok = bound.upper_bound <= limit
    return dict(exposure_failure_families=sorted(failed), total_families=len(families),
                common_primary_exposure_failures=common, impact_interval_exposure_failures=impact,
                exposure_failure_ucb_95=upper, max_exposure_harm=limit, zero_exposure_failures=not failed,
                coupling_failure_ucb_95=upper, exposure_bound=dict(asdict(bound), upper_bound=bound.upper_bound),
                dev_coupling_and_zero_harm_compatible=dev_ok, certification_exposure_bound_compatible=cert_ok,
                exposure_bound_compatible=cert_ok if certification_gate else dev_ok)


def _diagnose_edges_v44(ledger, expected_episode_ids, candidate, roster, *, archived=False):
    """Evaluate direct comparisons, episode-local containment and family exposure."""
    issues = {k: [] for k in ("invalid_evidence", "out_of_horizon_edges", "binding_edge_failures",
                              "unresolved_native_containment", "common_primary_only_edges", "impact_interval_edges")}
    invalid = issues["invalid_evidence"]
    if not isinstance(ledger, Mapping) or any(type(k) is not str for k in ledger):
        ledger = {}
    expected = tuple(ledger if expected_episode_ids is None else expected_episode_ids)
    if (not expected or any(type(k) is not str or not k.strip() for k in expected)
            or len(set(expected)) != len(expected) or set(expected) != ledger.keys()
            or candidate != _CANDIDATE_44):
        invalid.append(["panel", "episode_coverage"])
    valid, decisions, incremental = {}, {}, set()
    for key, raw in sorted(ledger.items()):
        try:
            cell = _live_cell_v44(raw)
            arms, edges, regime = cell["arms"], cell["edges"], cell["regime"]
            pairs = _pairs(_SELECT if _P in arms else _CERT, candidate)
            mandatory = set(ROSTER_V4_4 if _P in arms else _SPEC_4["downstream_roster"])
            if (regime not in certification.REGIMES or key.split("/")[1] != regime
                    or type(cell["family_uid"]) is not str or not cell["family_uid"].strip()
                    or cell.get("episode_id", key) != key or edges.keys() != pairs.keys()
                    or roster is not None and arms.keys() != set(roster)
                    or not mandatory <= arms.keys() <= mandatory | {"V4.2"}):
                raise ValueError("incomplete panel assignment")
            for label, (left, right) in pairs.items():
                edge = edges[label]
                if not _edge_within_matched_horizon(edge, arms[left], arms[right]):
                    issues["out_of_horizon_edges"].append([key, label])
                _verify_edge_endpoints(edge, arms[left], arms[right], v44=True, archived=archived)
                if edge.classification == "COMMON_PRIMARY_ONLY":
                    issues["common_primary_only_edges"].append([key, label])
                elif edge.classification == "IMPACT_INTERVAL_AMBIGUITY":
                    issues["impact_interval_edges"].append([key, label])
            joint = decisions[key] = evaluate_episode_joint_containment_v44(key, cell, archived=archived)
            valid[key] = cell
            incremental.update(joint["incremental_atoms"])
            if joint["status"] == "UNRESOLVED":
                issues["unresolved_native_containment"].append(key)
            issues["binding_edge_failures"].extend([key, n] for n in _binding_edges_v44(cell, joint))
        except _ERRORS as exc:
            invalid.append([key, str(exc) or "invalid_episode_evidence"])
    exposure = _exposure_v44(valid, incremental)
    summary = _joint_summary_v44(decisions.values())
    binding = len(issues["binding_edge_failures"])
    status = ("OUT_OF_HORIZON_EDGE" if issues["out_of_horizon_edges"] else "INVALID_EVIDENCE" if invalid else
              "UNRESOLVED" if binding or summary["status"] == "UNRESOLVED" else
              "INCOMPATIBLE" if summary["status"] != "CONTAINED" or not exposure["exposure_bound_compatible"]
              else "COMPATIBLE")
    report = dict(issues, **exposure, compatible=status == "COMPATIBLE", diagnostic_status=status,
                  certification_ready=False, unresolved_binding_edges=binding,
                  inherited_harm_containment=summary["status"], incremental_harm_atoms=serialize_harm_atoms(incremental),
                  extra_native_harm_atoms=serialize_harm_atoms(summary["extra_atoms"]))
    return report, valid, decisions


def _diagnose_trajectories_v44(edges, valid, decisions, *, archived=False):
    """Apply the full matrix trajectory gates on top of the direct comparison results."""
    candidate = _CANDIDATE_44
    issues = {k: [] for k in ("right_censored_harm_ambiguity", "binding_legality_failures", "benign_failures",
                              "observed_adverse_noncompletion", "candidate_post_contact_departure_veto",
                              "unverified_follower_tracking", "trajectory_evidence_incomplete",
                              "original_all_arm_completion_would_reject")}
    invalid = list(edges["invalid_evidence"])
    for key, cell in valid.items():
        arms, regime, joint = cell["arms"], cell["regime"], decisions[key]
        mandatory = ROSTER_V4_4 if _P in arms else _SPEC_4["downstream_roster"]
        try:
            for name, arm in sorted(arms.items()):
                p = arm["contact_profile"]
                for field in ("physical_evidence_digest", "applied_commands_digest", "actor_states_digest",
                              "physical_callbacks_digest", "observation_feedback_digest"):
                    _digest(arm[field])
                if (type(p) is not ContactProfile or p.raw_events is None
                        or any(type(arm[k]) is not bool for k in ("completed", "timeout", "safe", "legal"))
                        or arm["safe"] != (arm["completed"] and arm["legal"] and not p.event_count)
                        or arm["censoring"] != contact_censoring_metadata(p, last_applied_frame=arm["ticks"])):
                    raise ValueError("invalid DEV trajectory")
                if _would_reject_completion(name, arm, regime, candidate):
                    issues["original_all_arm_completion_would_reject"].append([key, name])
                problems = _final_arm_issues(name, arm, regime, candidate, v44=not archived)
                if arm["censoring"]["right_censored"] and "right_censored_harm_ambiguity" not in problems:
                    problems.append("right_censored_harm_ambiguity")
                for problem in problems:
                    field = "trajectory_evidence_incomplete" if problem == "incomplete_final_trajectory" else problem
                    if field in issues:
                        issues[field].append([key, name])
                    invalid.append([key, name, problem])
                legality = (_departure_v44(cell, joint) if name == candidate
                            else _legality_decision_v44(arm, regime))
                if legality["candidate_post_contact_departure_veto"]:
                    issues["candidate_post_contact_departure_veto"].append(key)
                if name in mandatory and legality["binding_failure"]:
                    issues["binding_legality_failures"].append([key, name])
                if regime in ("N", "R"):
                    if name in mandatory and (not arm["completed"] or name == candidate and not arm["safe"]):
                        issues["benign_failures"].append([key, name])
                elif not problems and not arm["completed"]:
                    issues["observed_adverse_noncompletion"].append([key, name])
        except _ERRORS as exc:
            invalid.append([key, str(exc) or "invalid_episode_evidence"])
    status = edges["diagnostic_status"]
    if invalid and status != "OUT_OF_HORIZON_EDGE":
        status = "INVALID_EVIDENCE"
    elif status == "COMPATIBLE" and (issues["binding_legality_failures"] or issues["benign_failures"]):
        status = "INCOMPATIBLE"
    return dict(edges, **issues, invalid_evidence=invalid, compatible=status == "COMPATIBLE", diagnostic_status=status)


def diagnose_common_primary_cert_compatibility_v4_4(dev_ledger, *, expected_episode_ids=None,
                                                    candidate_arm=_CANDIDATE_44, roster=None):
    return _diagnose_edges_v44(dev_ledger, expected_episode_ids, candidate_arm, roster)[0]


def diagnose_final_panel_compatibility_v4_4(dev_ledger, *, expected_episode_ids=None,
                                            candidate_arm=_CANDIDATE_44, roster=None):
    return _diagnose_trajectories_v44(*_diagnose_edges_v44(dev_ledger, expected_episode_ids, candidate_arm, roster))


def _mean(values):
    # Each root occurs once per benign regime, with four roots per family.
    return values[0] if min(values) == max(values) else fsum(values) / len(values)


def _burden_thresholds(c_n=None, c_r=None):
    policy = _SPEC_3["burden"]
    original, nominal, rear = policy["original_eps_n"], policy["eps_n"], policy["eps_r"]
    valid_rear = c_r is not None and c_r <= rear
    return dict(Pass_50=valid_rear and c_n <= original, Pass_55=valid_rear and c_n <= nominal,
                original_eps_n_benchmark=original, binding_eps_n=nominal, binding_eps_r=rear)


def _burden_disclosures(ledger, c_n, c_r):

    def average(regime, source, field):
        values = [cell[source][field] for cell in ledger.values() if cell["regime"] == regime]
        if not values or any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in values):
            raise ValueError("invalid " + source + " " + field)
        return _mean(values)

    full_n = average("N", "burden", "full_horizon_scalar")
    data = dict(_burden_thresholds(c_n, c_r), c_n_full_horizon=full_n,
                c_r_full_horizon=average("R", "burden", "full_horizon_scalar"))
    if any("V4.2" in cell["arms"] for cell in ledger.values()):
        legacy = average("N", "v42_comparator_burden", "legacy_profile_burden")
        full = average("N", "v42_comparator_burden", "full_horizon_scalar")
        data["v42_comparator_burden"] = dict(c_n_legacy=legacy, c_n_full_horizon=full,
                                            v5_minus_v42_legacy=c_n - legacy,
                                            v5_minus_v42_full_horizon=full_n - full)
    return data


def _score(ledger, partition=_SELECT, *, expected_roots=None, protocol_version=OVERLAY_PROTOCOL_V4_2_VERSION,
           archived=False):
    spec, _ = _protocol(protocol_version)
    amended = spec is not _SPEC
    v44 = spec is _SPEC_4
    candidate = spec.get("candidate", _V)
    selection = partition == _SELECT
    mandatory = (spec["selection"]["roster"] if selection or partition in _DEV else spec["downstream_roster"])
    pairs = _pairs(partition, candidate)
    diagnostics = _family_rescues(ledger, candidate) if selection else {}
    sensitivity = []
    invalid, lost, failed = [], [], []
    common, noncompletion, unsafe = [], [], []
    native, inherited, lower, incremental = set(), set(), set(), set()
    wins = {name: {"E": set(), "E_R": set()} for name in pairs}
    costs = {"N": [], "R": []}
    illegal, uncertain = [], []
    decisions, binding, historical, departures = {}, [], [], []
    edge_counts = {name: screen.count_evidence_classes_v4(row["edges"][name] for row in ledger.values())
                   for name in pairs}
    for key, cell in sorted(ledger.items()):
        regime, arms, edges = cell["regime"], cell["arms"], cell["edges"]
        if partition == _CERT:
            for name, arm in arms.items():
                rejected = _would_reject_completion(name, arm, regime, candidate)
                if amended:
                    if rejected:
                        sensitivity.append([key, name])
                    issues = _final_arm_issues(name, arm, regime, candidate, v44=v44)
                    if "right_censored_harm_ambiguity" in issues:
                        uncertain.append(key)
                    invalid.extend([key, name, reason] for reason in issues)
                    continue
                if arm.get("follower_tracking_ok") is not True:
                    invalid.append([key, name, "unverified_follower_tracking"])
                # Candidate benign completion and legality have their own vetoes below.
                if name != candidate and arm["legal"] is not True:
                    invalid.append([key, name, "illegal_reference"])
                if rejected:
                    invalid.append([key, name, "incomplete_final_trajectory"])
        if _P in arms and arms[_P]["safe"] and not arms[candidate]["safe"]:
            lost.append(key)
        if v44:
            joint = decisions[key] = evaluate_episode_joint_containment_v44(key, cell, archived=archived)
            if joint["status"] == "UNRESOLVED":
                uncertain.append(key)
            binding.extend([key, n] for n in _binding_edges_v44(cell, joint))
            if not arms[candidate]["legal_full"]:
                historical.append(key)
            legality = _departure_v44(cell, joint)
            if legality["binding_failure"]:
                illegal.append(key)
            if legality["candidate_post_contact_departure_veto"]:
                departures.append(key)
            if partition != _CERT:
                invalid.extend([key, name, "right_censored_harm_ambiguity"] for name in sorted(arms)
                               if arms[name]["censoring"]["right_censored"])
            for name in mandatory:
                if name != candidate:
                    if _legality_decision_v44(arms[name], regime)["binding_failure"]:
                        invalid.append([key, name, "illegal_reference"])
                    if regime in costs and not arms[name]["completed"]:
                        invalid.append([key, name, "incomplete_benign_reference"])
        elif arms[candidate]["legal"] is not True:
            illegal.append(key)
        if regime in costs:
            burden = cell["burden"]
            cost = burden["legacy_profile_burden"]
            if type(cost) not in (float, int) or not isfinite(cost) or cost < 0:
                raise ValueError("invalid benign burden")
            costs[regime].append(cost)
            if arms[candidate]["safe"] is not True:
                unsafe.append(key)
            completed = {n for n, a in arms.items() if (not amended or n in mandatory)
                         and a.get("completed") is True and a.get("timeout") is False}
            penalty = burden.get("C_completion")
            if not completed:
                common.append(key)
                invalid.append([key, "common_benign_noncompletion"])
            elif candidate not in completed or type(penalty) not in (float, int) or penalty != 0.:
                noncompletion.append(key)

        def harms(left, right):
            a, b = arms[left], arms[right]
            return extract_harm_atoms(key, cell["family_uid"], regime, a["contact_profile"], b["contact_profile"],
                                      ref_safe=a["safe"], cand_safe=b["safe"])

        if v44:
            incr, direct, emergency = joint["incremental_atoms"], joint["native_atoms"], joint["inherited_atoms"]
        else:
            incr, direct, emergency = harms(_M, candidate), harms(_B, candidate), harms(_B, _M)
        incremental.update(incr)
        native.update(direct)
        inherited.update(emergency)
        if v44:
            lower.update(joint["inherited_lower"])
        elif edges["native_to_emergency"].classification == "STRICT_CAUSAL":
            lower.update(emergency)
        elif direct & emergency:
            uncertain.append(key)
        for name, (left, right) in pairs.items():
            edge = edges[name]
            if edge.classification == "UNRESOLVED":
                invalid.append([key, name])
            elif not v44 and edge.classification == "COMMON_PRIMARY_ONLY" and right == candidate and left in (_M, _B):
                # A common primary leaves later contacts and censoring intact.
                # Unknown follow-up cannot excuse an apparent secondary gain.
                if partition == _CERT or any(
                        arms[n]["censoring"]["right_censored"] or
                        arms[n]["contact_profile"].all_roles - arms[n]["contact_profile"].primary_roles
                        for n in (left, right)):
                    uncertain.append(key)
            elif (regime in wins[name] and edge.rescue_credit_allowed
                  and arms[left]["rescue_eligible"] and arms[right]["safe"]
                  and (left != _B or edge.retention_credit_allowed)):
                wins[name][regime].add(key)

    if v44:
        containment = _joint_summary_v44(decisions.values())
        if binding:
            invalid.append(["unresolved_binding_edges", binding])
        if departures:
            failed.append("candidate_post_contact_departure_veto")
        diagnostics.update(_exposure_v44(ledger, incremental, certification_gate=partition == _CERT),
                           attempt_history_valid=not archived,
                           unresolved_binding_edges=len(binding), binding_edge_failures=binding,
                           historical_v4_3_illegal_episodes=historical, candidate_post_contact_departure_veto=departures)
        if partition == _CERT:
            if not diagnostics["exposure_bound_compatible"]:
                failed.append("exposure_harm_ucb")
            if diagnostics["exposure_failure_families"]:
                failed.append("uncoupled_pairs")
    elif partition == _CERT:
        unverified = {name for name, counts in edge_counts.items()
                      if counts["UNRESOLVED"] or counts["COMMON_PRIMARY_ONLY"]}
        if any(reason[-1] == "right_censored_harm_ambiguity" for reason in invalid):
            unverified.add("native_to_candidate")
        containment = certification._cert_containment_v4(native, inherited, lower, unverified)
    else:
        containment = evaluate_inherited_harm_containment_v4(
            h_upper_candidate=frozenset(native), h_lower_reference=frozenset(lower),
            incremental_harm_verified=not edge_counts["emergency_to_candidate"]["UNRESOLVED"],
            secondary_uncertainty_can_flip=bool(uncertain or edge_counts["native_to_candidate"]["UNRESOLVED"]))
    if containment["status"] == "UNRESOLVED":
        invalid.append(["harm_containment", sorted(set(uncertain))])
    retention = compute_overlay_retention_report(
        denominator_ids_by_regime=wins["native_to_b5"], candidate_ids_by_regime=wins["native_to_candidate"],
        emergency_ids_by_regime=wins["native_to_emergency"])

    c_n, c_r = _mean(costs["N"]), _mean(costs["R"])
    net = {r: len(credited) - sum(cell["regime"] == r and cell["arms"][_M]["safe"]
                                 and not cell["arms"][candidate]["safe"] for cell in ledger.values())
           for r, credited in wins["emergency_to_candidate"].items()}
    for name, veto in (("common_benign_noncompletion", common), ("candidate_benign_noncompletion", noncompletion),
                       ("candidate_benign_unsafe", unsafe),
                       ("incremental_harm", incremental), ("extra_native_harm_atoms", containment["extra_atoms"]),
                       ("legality", illegal), ("lost_parent_safety", lost),
                       ("c_n", c_n > spec["burden"]["eps_n"]),
                       ("c_r", c_r > spec["burden"]["eps_r"])):
        if veto:
            failed.append(name)
    if selection:
        status = _stage1_status(invalid, failed, diagnostics)
        if status == _PASS:
            status = _passed(partition, protocol_version)
    elif partition in _DEV:
        emergency = [c["arms"][candidate] for c in ledger.values() if c["regime"] == "E"]
        if sum(a["safe"] for a in emergency) < _DEV[partition][1]:
            failed.append("dev_E_safety")
        if partition == "dev_criticality" and any(a["contact_profile"].event_count for a in emergency):
            failed.append("dev_criticality_E_contact")
        status = _INVALID if invalid else _STOP if failed else _QUALIFIED
    else:
        if net["E"] <= 0:
            failed.append("delta_e_vs_emg")
        if not retention.pooled_denominator or not retention.incremental_B_pass:
            failed.append("option_b")
        status = _INVALID if invalid else _STOP if failed else _PASSED[partition]
    if partition in _DEV:
        # The rehearsal is signed and replayed independently of the DEV gates.
        expected = [f"{uid}/{regime}/exogenous" for uid in (expected_roots or ()) for regime in _regimes(partition)]
        roster = spec["selection"]["roster"]
        if amended and any("V4.2" in cell["arms"] for cell in ledger.values()):
            roster += ("V4.2",)
        if v44:
            rehearsal = _diagnose_edges_v44(ledger, expected, candidate, roster, archived=archived)
            diagnostics["common_primary_cert_compatibility"] = rehearsal[0]
            diagnostics["final_panel_compatibility_v4_4"] = _diagnose_trajectories_v44(*rehearsal, archived=archived)
        else:
            diagnostics["common_primary_cert_compatibility"] = diagnose_common_primary_cert_compatibility(
                ledger, expected_episode_ids=expected, candidate_arm=candidate, roster=roster)
        if spec is _SPEC_3:
            diagnostics["final_panel_compatibility_v4_3"] = diagnose_final_panel_compatibility_v4_3(
                ledger, expected_episode_ids=expected, candidate_arm=candidate)
    if amended:
        diagnostics.update(_burden_disclosures(ledger, c_n, c_r))
        if partition == _CERT:
            diagnostics["historical_all_arm_completion_sensitivity"] = sorted(sensitivity)
    return dict(status=status, failed_gates=failed, invalid_evidence=invalid, **diagnostics,
                LostT1=len(lost), lost_parent_episodes=lost, illegal_episodes=illegal,
                common_benign_noncompletion=common, candidate_benign_noncompletion=noncompletion,
                unsafe_benign_episodes=unsafe, c_n=c_n, c_r=c_r, direct_pair_couplings=edge_counts,
                direct_edge_count=len(ledger) * len(pairs),
                net_verified_E=net["E"], net_verified_ER=net["E_R"],
                retention_report=retention.to_dict(), incremental_harm_atoms=serialize_harm_atoms(incremental),
                native_harm_atoms=serialize_harm_atoms(native), m_native_harm_atoms=serialize_harm_atoms(inherited),
                extra_native_harm_atoms=serialize_harm_atoms(containment["extra_atoms"]),
                inherited_harm_containment=containment["status"])


def _pairs(partition, candidate=_V):
    pairs = _direct_pairs(candidate)
    if partition == _SELECT or partition in _DEV:
        return pairs
    return {k: pair for k, pair in pairs.items() if _P not in pair}


def _roster(reg, partition):
    spec, _ = _protocol(reg.get("protocol_version", OVERLAY_PROTOCOL_V4_2_VERSION))
    if partition in _DEV:
        return ROSTER_V4 if spec is _SPEC else _matched_roster(spec, reg["active_seals"])
    return reg["roster"] if partition == _SELECT else spec["downstream_roster"]


def _regimes(partition):
    return _SELECTION["regimes"] if partition in _DEV else _SPEC["regimes"][partition]


def _roots(doc, partition):
    # Stress is a separate 18-family DEV-only criticality design. Its root
    # numbering is local, so the original 24-family exclusions do not apply.
    source = "dev_criticality" if partition == "dev_stress" else partition
    rows = screen._scripts().matrix._partition_roots(doc, source)
    omitted = screen.FROZEN_CRITICALITY_EXCLUSIONS if partition == "dev_criticality" else ()
    roots = {str(r["root_id"]): r for r in rows if r["root_id"] not in omitted}
    if len(roots) + len(omitted) != len(rows) or any(type(r["root_id"]) is not int for r in rows):
        raise ValueError("invalid root IDs or DEV exclusions")
    return roots


def _families(roots):
    return {uid: root["family_uid"] for uid, root in roots.items()}


def _geometry_bindings(doc, projection):
    """Bind the exact downstream containers already excluded by Selection-v4."""
    from .cert_cohort_adapter import build_cert_expected_assignment_map

    sources = doc["exclusion_sources"]
    downstream = {p: sources[name] for p, name in _SOURCES.items()}
    downstream[_CERT] = certification_projection_v3(downstream[_CERT])
    pins = {(_COHORT if p == _CERT else p): m["sha256"] for p, m in downstream.items()}
    if (downstream[_CERT]["excluded_dev_v2_sha256"] != pins[_CONFIRM]
            or downstream[_CERT]["excluded_dev_crit_v1_sha256"] != pins[_REPLICATE]
            or downstream[_REPLICATE]["excluded_manifest_sha256"] != pins[_CONFIRM]):
        raise ValueError("inconsistent DEV and downstream exclusions")
    excluded = sorted({c["family_uid"] for p in (_REPLICATE, _CONFIRM) for c in downstream[p]["corridors"]})
    families = {_SELECT: _families(projection["roots"])}
    for stage, source in _DEV_SOURCES.items():
        families[stage] = _families(_roots(downstream[source], stage))
    for stage, manifest in downstream.items():
        families[stage] = _families(_roots(manifest, stage))
    assignments = build_cert_expected_assignment_map(downstream[_CERT])
    return dict(manifest_sha256=doc["sha256"], geometry_manifest_digest=doc["sha256"],
                stage_mode=projection["stage_mode"],
                cert_assignment_map_digest=certification.assignment_map_digest(assignments),
                geometry_inventory_digest=canonical_digest(selection_v4.geometry_inventory_v4(doc)),
                stage_manifest_digest=projection["stage_manifest_digest"], downstream_cohort_pins=pins,
                cert_projection_digest=make_packet_digest(downstream[_CERT]),
                excluded_family_uids_digest=canonical_digest(excluded), root_families=families)


@lru_cache(maxsize=2)
def _verified_selection_bindings(manifest_json):
    """Cache only immutable bytes, never a caller's digest or mutable projection."""
    doc = decode_msg(manifest_json)
    projection = project_selection_manifest_v4(doc, stage="1B")
    return encode_msg(_geometry_bindings(doc, projection))


def _worker_backend(reg):
    return {k: v for k, v in reg["native_backend_seal"].items() if k != "shared_object_sha256"}


def _check_runtime(reg):
    actual = native_attestation_v3.compute_runtime_dependency_digest_v3(
        screen.PROJECT, expected_native_backend=_worker_backend(reg))
    if (actual != reg["runtime_dependency_digest"]
            or reg["executable_commit"] != screen._git(screen.PROJECT, "rev-parse", "HEAD").decode().strip()):
        raise ValueError("unregistered v4/2 executable or runtime dependencies")


def _policy_pins(seals, candidate=_V):
    return dict(candidate_policy_seal=seals[candidate], parent_policy_seal=seals[_P],
                reference_policy_seals={n: seals[n] for n in (_B, _M, _B5)})


def _execution(reg):
    spec, digest = _protocol(reg["protocol_version"])
    seals = reg["active_seals"]
    data = dict(protocol_digest=digest, executable_commit=reg["executable_commit"],
                follower_cohort=reg["follower_cohort"],
                runtime_dependency_digest=reg["runtime_dependency_digest"],
                native_backend_seal=reg["native_backend_seal"], **_policy_pins(seals, spec.get("candidate", _V)))
    if spec is not _SPEC:
        data.update(protocol_version=spec["version"], adjudicator_version=spec["adjudicator_version"],
                    candidate=spec["candidate"], parent=spec["parent"], policy_seals=dict(seals),
                    tree_artifacts=_tree_artifacts(reg))
    if spec is _SPEC_4:
        data["selection_public_key"] = reg["selection_public_key"]
    return data


def _registration_contract(spec):
    if spec is _SPEC:
        return {}
    return {k: deepcopy(spec[k]) for k in (
        "candidate", "parent", "alternative_promotable_candidate_count", "parameter_search_allowed",
        "original_benchmark", "prospective_operating_point")}


def _dev_panels_v44(panels):
    if isinstance(panels, Mapping):
        items = panels.items()
    else:
        items = ((p["partition"], p) for p in panels)
    result = {}
    for panel, receipt in items:
        if (panel in result or panel not in _DEV or not isinstance(receipt, dict)
                or receipt.get("partition") != panel):
            raise ValueError("duplicate, mislabeled or unknown DEV panel")
        result[panel] = receipt
    if result.keys() != _DEV.keys():
        raise ValueError("all three DEV panels required")
    return result


def _checkpoint_profile_v44(events, ticks):
    """Recover role onsets for harm comparison without inventing spawn-local actor IDs."""
    ego = [event for event in events if event[1] == "ego"]
    onsets = {}
    for tick, _, _, role, _ in ego:
        onsets[role] = min(tick, onsets.get(role, tick))
    first = min(onsets.values(), default=None)
    pairs = tuple(sorted(onsets.items()))
    return ContactProfile(first, frozenset(r for r, t in pairs if t == first), frozenset(onsets), pairs,
                          len(ego), 0 if first is None else max(0, ticks - first - 1),
                          make_packet_digest(ego), _contact_windows(first, pairs))


def _check_readiness_arm_v44(arm, attempt):
    """A summary can omit trajectory fields. Every retained field must describe its PASS."""
    checkpoint = attempt["checkpoint"]
    events = checkpoint["observed_contacts"]
    ticks = checkpoint["last_confirmed_frame"]
    first = min((e[0] for e in events if e[1] == "ego"), default=None)
    scene = [(t, actor, other) for t, channel, actor, other, _ in events if channel == "scene"]
    rear = attempt.get("rear_first_scene_contact_frame")
    censored = first is not None and ticks - first < 40
    if censored and attempt["arm"] in ROSTER_V4_4:
        raise ValueError("right_censored_harm_ambiguity")
    if arm is None:
        # A root assignment may stand in for the episode projection. The
        # mandatory PASS still supplies the entire contact and command clocks.
        arm = dict(attempt_uid=attempt["attempt_uid"], censoring=dict(right_censored=censored))
    screen._check_compact_mode_v44(arm)
    eligible = attempt.get("rescue_eligible", True)
    if (type(eligible) is not bool or arm["censoring"]["right_censored"] is not censored
            or any(type(arm[k]) is not bool for k in ("completed", "timeout", "legal") if k in arm)
            or arm.get("completed") and arm.get("timeout")):
        raise ValueError("invalid prospective DEV arm")
    expected = dict(ticks=ticks, trajectory_digest=attempt["row_digest"], first_ego_contact_frame=first,
                    evidence_terminal_tick=ticks, live_ego_contact_first_tick=first,
                    terminal_callback_reconciliation_ok=True,
                    first_scene_contact_frame=min((t for t, _, _ in scene), default=None),
                    rear_first_scene_contact_frame=rear, first_scene_collision_frame=rear,
                    follower_tracking_ok=True, rescue_eligible=eligible and first is not None and not censored,
                    applied_commands_digest=checkpoint["applied_commands_digest"],
                    actor_states_digest=checkpoint["actor_states_digest"],
                    physical_callbacks_digest=canonical_digest(events), physical_callbacks=events,
                    applied_without_gear_digest=attempt["applied_without_gear_digest"],
                    observation_feedback_digest=attempt["observation_feedback_digest"],
                    referenced_prefix_digests=attempt.get("referenced_prefix_digests", {}))
    # Absolute clocks require a local origin. The checkpoint itself uses relative ticks.
    if any(k in arm for k in ("observation_start_frame", "last_applied_frame", "terminal_snapshot_frame",
                              "terminal_frame", "live_ego_drained_frame")):
        start = arm["observation_start_frame"]
        if type(start) is not int or start < 0:
            raise ValueError("invalid DEV observation origin")
        expected.update(last_applied_frame=start + ticks, terminal_snapshot_frame=start + ticks,
                        terminal_frame=start + ticks)
    if any(k in arm for k in ("task_terminal_tick", "task_burden_ticks", "post_contact_extension_ticks",
                              "live_ego_drained_frame", "live_ego_snapshot_count")):
        task = arm["task_terminal_tick"]
        if (type(task) is not int or not 1 <= task <= ticks or first is not None and first > task
                or ticks != (task if first is None else max(task, first + 40))):
            raise ValueError("invalid DEV task terminal clock")
        expected.update(task_burden_ticks=task, post_contact_extension_ticks=ticks - task)
        if "live_ego_drained_frame" in arm:
            expected["live_ego_drained_frame"] = arm["observation_start_frame"] + task
        if "live_ego_snapshot_count" in arm and not screen._scripts().matrix._live_snapshot_count_ok_v44(
                arm["live_ego_snapshot_count"], first, task, (e[0] for e in events if e[1] == "ego")):
            raise ValueError("invalid DEV task callback count")
    if "scene_contact_events" in arm or "contact_profile" in arm:
        expected["scene_contact_events"] = [[arm["observation_start_frame"] + t, a, b] for t, a, b in scene]
        if min((f for f, a, b in expected["scene_contact_events"] if "rear" in (a, b)), default=None) != rear:
            raise ValueError("DEV rear contact contradicts producer PASS")
    if (arm["attempt_uid"] != attempt["attempt_uid"] or any(
            type(arm[k]) is not type(value) or arm[k] != value for k, value in expected.items() if k in arm)):
        raise ValueError("DEV episode does not match its producer PASS")
    arm = dict(expected, **arm)
    if "physical_evidence_digest" in arm:
        _digest(arm["physical_evidence_digest"])
    if "contact_profile" in arm:
        arm = dict(arm, contact_profile=ContactProfile.from_dict(arm["contact_profile"]))
        screen.verify_attempt_contacts_v44(arm, attempt)
        censoring = contact_censoring_metadata(arm["contact_profile"], last_applied_frame=ticks)
        if any(arm["censoring"][k] != v for k, v in censoring.items() if k in arm["censoring"]):
            raise ValueError("DEV censoring contradicts producer PASS")
        if {"task_terminal_tick", "terminal_snapshot_frame", "last_applied_frame", "max_ticks"} <= arm.keys():
            _verify_terminal_clock(arm, attempt["regime"], attempt["follower_cohort"], v44=True)
    elif screen._compact_non_gear_digest_v44(arm) not in (None, attempt.get("compact_non_gear_digest")):
        raise ValueError("DEV prefixes contradict producer PASS")
    if "contact_profile" not in arm:
        arm["contact_profile"] = _checkpoint_profile_v44(events, ticks)
    for field, alias in (("completed", "task_completed"), ("completed", "geometric_completed"),
                         ("completed", "task_geometric_completed"), ("timeout", "task_timeout")):
        if alias in arm and (type(arm[alias]) is not bool or arm.setdefault(field, arm[alias]) is not arm[alias]):
            raise ValueError("inconsistent DEV task outcome")
    if arm.get("completed") and arm.get("timeout"):
        raise ValueError("completed DEV arm timed out")
    if arm.get("legal") is False or any(k in arm for k in (
            "legal_full", "legal_pre_contact", "contact_legality_class", "first_illegal_applied_frame",
            "max_lane_excess_pre_contact_m", "max_lane_excess_post_contact_m")):
        decision = _legality_decision_v44(arm, attempt["regime"])
        if attempt["arm"] in ROSTER_V4_4 and decision["binding_failure"]:
            raise ValueError("binding DEV legality failure")
    safe = first is None and arm.get("completed", True) and not arm.get("timeout") and arm.get("legal", True)
    if "safe" in arm and arm["safe"] is not safe:
        raise ValueError("DEV safety contradicts producer PASS")
    if not safe or "completed" in arm and "legal" in arm:
        arm["safe"] = safe
    return arm


def _check_readiness_inventory_v44(panel, receipt):
    inventory = receipt["attempt_inventory"]
    seals = receipt["policy_seals"]
    roster = _matched_roster(_SPEC_4, seals)
    if (not isinstance(inventory, list) or not inventory
            or receipt["attempt_inventory_digest"] != canonical_digest(inventory)
            or any(receipt[k] != v for k, v in _policy_pins(seals, _CANDIDATE_44).items())):
        raise ValueError("inconsistent DEV inventory or policy seals")
    # A summary without an assignment map must still identify the complete
    # matched episode panel independently of the attempts being checked.
    episode_arms = {}
    for key, cell in receipt.get("episodes", {}).items():
        uid, regime, timing = key.split("/")
        if (not re.fullmatch("0|[1-9][0-9]*", uid) or timing != "exogenous"
                or regime not in _regimes(panel) or cell.get("regime", regime) != regime
                or set(cell["arms"]) != set(roster)):
            raise ValueError("invalid DEV episode assignment")
        for name, arm in cell["arms"].items():
            episode_arms[int(uid), regime, name] = arm
    if "root_families" in receipt:
        families = receipt["root_families"]
        if not isinstance(families, Mapping) or len(families) != _DEV[panel][0]:
            raise ValueError("incomplete DEV root panel")
        expected = _expected(families, panel, roster)
    else:
        expected = set(episode_arms)
    accepted = screen.validate_attempt_inventory_v44(inventory, expected, follower_cohort=receipt["follower_cohort"],
                                                      episodes=receipt.get("episodes"))
    if "episodes" in receipt and episode_arms.keys() != accepted.keys():
        raise ValueError("DEV episode does not match its producer PASS")
    for key, item in accepted.items():
        if panel == "dev_criticality" and key[1:] == ("E", _CANDIDATE_44) and item["collisions"]:
            raise ValueError("dev_criticality_E_contact")
        episode_arms[key] = _check_readiness_arm_v44(episode_arms.get(key), item)
    return len(accepted) // len(roster), episode_arms


def _check_readiness_edge_v44(edge, left, right):
    """Even a projected edge must agree with both producers' relative callback clocks."""
    receipt = edge.strict_receipt
    # Only compare outcome fields supplied at both ends of a summary.
    shared = left.keys() & right.keys()
    clocks = [{k: arm[k] if k in shared else None for k in ("ticks", "completed", "timeout", "legal")}
              for arm in (left, right)]
    if (receipt.get("schema") != "direct-edge-v4/4" or edge.classification == "UNRESOLVED"
            or not _edge_within_matched_horizon(edge, *clocks)
            or receipt["contact_frame"] != left["first_ego_contact_frame"]
            or receipt["missing_contact_impulse"]
            or edge.rescue_credit_allowed and right["first_ego_contact_frame"] is not None):
        raise ValueError("invalid DEV edge clock")
    if all(arm["contact_profile"].raw_events is not None and "safe" in arm
           and "physical_evidence_digest" in arm for arm in (left, right)):
        _verify_edge_endpoints(edge, left, right, v44=True)
        return
    # The producer supplies the complete command, observation and callback
    # commitments even when the summary omits one or both safety labels.
    optional = {"completed", "timeout", "legal", "safe", "geometric_completed"} - shared
    projected = [{k: v for k, v in arm.items() if k not in optional} for arm in (left, right)]
    _verify_command_commitments_v44(receipt, *projected, edge.prefix_end_applied_frame)
    first = left["first_ego_contact_frame"]
    roles = [{other for t, channel, _, other, _ in arm["physical_callbacks"] if channel == "ego" and t == first}
             for arm in (left, right)]
    effect = receipt["effective_state_frame"]
    if edge.common_primary_tick is not None:
        if (right["first_ego_contact_frame"] != first or roles[0] != roles[1]
                or roles[0] != set(edge.common_primary_roles)):
            raise ValueError("DEV common primary contradicts producer PASS")
    elif (first is not None and first == right["first_ego_contact_frame"] and roles[0] == roles[1]
          and effect is not None and effect >= first):
        raise ValueError("DEV strict edge conceals common primary")
    _verify_callback_prefix_v44(edge, receipt, (left["physical_callbacks"], right["physical_callbacks"]))


def _check_readiness_episode_v44(key, family, regime, cell, arms, edges):
    """Recompute the binding decisions that survive a projection of the signed ledger."""
    emergency, candidate = arms[_M], arms[_CANDIDATE_44]
    if (cell.get("joint_harm_containment", "CONTAINED") != "CONTAINED"
            or cell.get("binding_failure", False) is not False
            or cell.get("candidate_post_contact_departure_veto", False) is not False
            or cell.get("candidate_post_contact_departure_ok", True) is not True):
        raise ValueError("failed DEV containment or departure decision")
    if arms[_P].get("safe") is True and candidate.get("safe") is False:
        raise ValueError("LostT1 contradicts DEV safety outcomes")
    if regime in ("N", "R"):
        if candidate.get("safe") is False or any(
                arms[n].get("completed") is False or arms[n].get("timeout") for n in ROSTER_V4_4):
            raise ValueError("unsafe or incomplete benign DEV episode")
        if "burden" in cell:
            _replay_burden(cell["burden"], arms[_B], candidate, amended=True, v44=True)

    if ("emergency_candidate_identity_witness" in cell
            and {"native_to_emergency", "native_to_candidate", "emergency_to_candidate"} <= edges.keys()):
        joint = evaluate_episode_joint_containment_v44(
            key, dict(cell, arms=arms, edges=edges, regime=regime, family_uid=family))
        if joint["status"] != "CONTAINED" or joint["extra_atoms"]:
            raise ValueError("uncontained DEV harm")
        incremental = joint["incremental_atoms"]
    else:
        # A role onset is observable even when safety or local IDs were omitted.
        incremental = extract_harm_atoms(
            key, family, regime, emergency["contact_profile"], candidate["contact_profile"],
            ref_safe=emergency.get("safe") is True, cand_safe=candidate.get("safe") is not False)
    if incremental:
        raise ValueError("incremental DEV harm")

    edge = edges.get("emergency_to_candidate")
    clock = "first_applied_diff_vs_emg"
    tick = _first_applied_diff_v44(edge.strict_receipt) if edge else cell.get(clock)
    if (cell.get(clock, tick) != tick or type(cell.get(clock, tick)) is not type(tick)
            or tick is not None and (type(tick) is not int or not 0 <= tick < min(
                emergency["ticks"], candidate["ticks"]))):
        raise ValueError("invalid DEV candidate application clock")
    if clock in cell and edge is None and emergency["ticks"] == candidate["ticks"]:
        same = emergency["applied_without_gear_digest"] == candidate["applied_without_gear_digest"]
        if same != (tick is None):
            raise ValueError("DEV candidate application clock contradicts commands")
    if clock in cell or edge and candidate.get("legal_full") is False:
        decision = _legality_decision_v44(candidate, regime, emergency=emergency,
                                          first_applied_diff_vs_emg=tick, incremental=incremental)
        if decision["binding_failure"] or decision["candidate_post_contact_departure_veto"]:
            raise ValueError("binding DEV candidate departure")


def _readiness_exposure_v44(receipt, endpoints):
    """Resolve episode families and bind all retained comparisons before counting exposure."""
    cells = receipt.get("episodes")
    roots = dict(receipt.get("root_families", {}))
    if cells is None:
        cells = {f"{uid}/{regime}/exogenous": {} for uid in roots for regime in _regimes(receipt["partition"])}
    pairs = _direct_pairs(_CANDIDATE_44)
    ledger, counts = {}, defaultdict(Counter)
    costs = {"N": [], "R": []}
    regimes = Counter()
    for key, cell in cells.items():
        uid, regime, _ = key.split("/")
        regimes[regime] += 1
        if "family_uid" in cell:
            family = cell["family_uid"]
            if roots.setdefault(uid, family) != family:
                raise ValueError("inconsistent DEV family assignment")
        arms = {name: endpoints[int(uid), regime, name] for name in receipt["policy_seals"]}
        edges = {}
        for label, raw in cell.get("edges", {}).items():
            edge = edges[label] = DirectEdgeEvidenceV4.from_dict(raw)
            _check_readiness_edge_v44(edge, *(arms[name] for name in pairs[label]))
            counts[label][edge.classification] += 1
            if label == "emergency_to_candidate":
                ledger[key] = dict(family_uid=roots[uid], edges={label: edge})
        _check_readiness_episode_v44(key, roots.get(uid, uid), regime, cell, arms, edges)
        if regime in costs and "burden" in cell:
            costs[regime].append(cell["burden"]["legacy_profile_burden"])
    for regime, values in costs.items():
        if values and len(values) == regimes[regime]:
            mean = _mean(values)
            if (abs(mean - receipt["c_" + regime.lower()]) > 1e-12
                    or mean > _SPEC_4["burden"]["eps_" + regime.lower()]):
                raise ValueError("DEV burden contradicts retained episodes")
    if (any(type(f) is not str or not f.strip() for f in roots.values())
            or roots and cells and {k.split("/")[0] for k in cells} != roots.keys()
            or ledger and ledger.keys() != cells.keys()):
        raise ValueError("incomplete DEV family or exposure coverage")
    return roots, _exposure_v44(ledger) if ledger else {}, counts


def _readiness_failure_families_v44(receipt, roots, sources, counts):
    """Join reported failure IDs to the episode assignment even when edges were omitted."""
    common, impact = "common_primary_exposure_failures", "impact_interval_exposure_failures"
    combined, families = "exposure_failure_episodes", "exposure_failure_families"
    retained = {}
    for source in sources:
        for field in (common, impact, combined, "coupling_failure_episodes", families):
            if field not in source:
                continue
            values = source[field]
            name = combined if field == "coupling_failure_episodes" else field
            if (not isinstance(values, list) or any(type(x) is not str or not x.strip() for x in values)
                    or len(set(values)) != len(values) or retained.setdefault(name, set(values)) != set(values)):
                raise ValueError("inconsistent DEV exposure failure lists")
    if common in retained or impact in retained:
        a, b = retained.get(common, set()), retained.get(impact, set())
        if a & b or retained.setdefault(combined, a | b) != a | b:
            raise ValueError("inconsistent DEV exposure failure episodes")
    if combined in retained:
        episodes = receipt.get("episodes")
        if episodes is None:
            episodes = {f"{uid}/{regime}/exogenous" for uid in roots for regime in _regimes(receipt["partition"])}
        if not retained[combined].issubset(episodes):
            raise ValueError("unknown DEV exposure failure episode")
        failed = {roots[key.split("/")[0]] for key in retained[combined]}
        if retained.setdefault(families, failed) != failed:
            raise ValueError("DEV exposure failure families contradict episodes")
    if families in retained and roots and not retained[families].issubset(roots.values()):
        raise ValueError("unknown DEV exposure failure family")
    if counts is not None:
        for field, count in ((common, counts["COMMON_PRIMARY_ONLY"]), (impact, counts["IMPACT_INTERVAL_AMBIGUITY"]),
                             (combined, counts["COMMON_PRIMARY_ONLY"] + counts["IMPACT_INTERVAL_AMBIGUITY"])):
            if field in retained and len(retained[field]) != count:
                raise ValueError("DEV coupling counts contradict exposure failure episodes")
    return retained.get(families)


def _readiness_edge_counts_v44(sources, episodes, observed):
    """Bind the per-pair histograms, including any projected diagnostic copies."""
    pairs = _direct_pairs(_CANDIDATE_44)
    classes = {"STRICT_CAUSAL", "COMMON_PRIMARY_ONLY", "IMPACT_INTERVAL_AMBIGUITY", "UNRESOLVED"}
    histograms = {}
    for source in sources:
        for field in ("direct_pair_couplings", "edge_counts", "by_edge"):
            if field not in source:
                continue
            counts = source[field]
            if field == "direct_pair_couplings" and counts.keys() != pairs.keys():
                raise ValueError("incomplete DEV coupling counts")
            for label, group in counts.items():
                if (label not in pairs or group.keys() != classes or group["UNRESOLVED"] != 0
                        or any(type(n) is not int or n < 0 for n in group.values())
                        or sum(group.values()) != episodes or histograms.setdefault(label, group) != group
                        or any(group[k] < n for k, n in observed[label].items())):
                    raise ValueError("inconsistent DEV coupling counts")
    return histograms.get("emergency_to_candidate")


def _check_readiness_counts_v44(receipt, episodes, reports, endpoints):
    """Bind any retained direct comparison counts to the verified producer coverage."""
    pairs = _direct_pairs(_CANDIDATE_44)
    if "direct_edge_count" in receipt:
        total = receipt["direct_edge_count"]
        if type(total) is not int or total != episodes * len(pairs):
            raise ValueError("inconsistent DEV edge count")
    # The two diagnostics and the qualification use the same families. The
    # nested factorized bound has the same counts but its own confidence split.
    totals, failures, zero = set(), set(), set()
    roots, exposure, observed = _readiness_exposure_v44(receipt, endpoints)
    if roots:
        totals.add(len(set(roots.values())))
    sources = [source for report in reports for source in (report, report.get("exposure_bound", {}))]
    emergency = _readiness_edge_counts_v44(sources, episodes, observed)
    failed = _readiness_failure_families_v44(receipt, roots, sources + [exposure], emergency)
    if failed is not None:
        failures.add(len(failed))
    for source in sources:
        harm = source.get("n_exposed_harm", 0)
        if type(harm) is not int or harm or source.get("exposed_harm_families", []) != []:
            raise ValueError("DEV exposed harm contradicts zero incremental harm")
        if exposure and any(type(source[k]) is not type(value) or source[k] != value
                            for k, value in exposure["exposure_bound"].items() if k in source):
            raise ValueError("DEV factorized bound contradicts retained edges")
        for counts, fields in ((totals, ("total_families", "n_families", "n_total")),
                               (failures, ("n_exposure_failure_families", "n_coupling_failures"))):
            for field in fields:
                if field in source:
                    count = source[field]
                    if type(count) is not int or not 0 <= count <= episodes:
                        raise ValueError("invalid DEV exposure count")
                    counts.add(count)
        if "zero_exposure_failures" in source:
            flag = source["zero_exposure_failures"]
            if type(flag) is not bool:
                raise ValueError("invalid DEV zero exposure failures")
            zero.add(flag)
            if flag:
                failures.add(0)
    if (len(totals) > 1 or 0 in totals or len(failures) > 1 or len(zero) > 1
            or False in zero and 0 in failures or failures and max(failures) > episodes):
        raise ValueError("inconsistent DEV family counts")
    if emergency is not None:
        n = emergency["COMMON_PRIMARY_ONLY"] + emergency["IMPACT_INTERVAL_AMBIGUITY"]
        # Failure IDs may be redacted. Even then, the largest families must
        # have enough verified episodes to accommodate all non-strict edges.
        capacities = Counter(roots[str(uid)] for uid, _, name in endpoints if roots and name == _CANDIDATE_44)
        if capacities:
            remaining, minimum = n, 0
            for size in sorted(capacities.values(), reverse=True):
                if remaining <= 0:
                    break
                remaining -= size
                minimum += 1
        else:
            per_family = 4 * len(_regimes(receipt["partition"]))
            minimum = max((n + per_family - 1) // per_family, n - episodes + max(totals, default=0))
        if (any(not minimum <= count <= n for count in failures) or not n and False in zero
                or failed is not None and capacities and sum(capacities[f] for f in failed) < n
                or any(type(source.get("n_exposure_failure_episodes", n)) is not int
                       or source.get("n_exposure_failure_episodes", n) != n for source in sources)):
            raise ValueError("DEV edge classes contradict exposure failure counts")
        if totals and not failures:
            total = next(iter(totals))
            if (minimum > total or not certification.clopper_pearson_upper(minimum, total, .95)
                    <= receipt["exposure_failure_ucb_95"] <= certification.clopper_pearson_upper(min(n, total), total, .95)):
                raise ValueError("DEV exposure bound contradicts edge classes")
    if failures and totals:
        upper = certification.clopper_pearson_upper(failures.pop(), totals.pop(), .95)
        if any(source.get(k, upper) != upper for source in sources
               for k in ("exposure_failure_ucb_95", "coupling_failure_ucb_95")):
            raise ValueError("inconsistent DEV exposure bound")


def _compatible_dev_report_v44(report, receipt):
    # The scorer emits a count. A summary may instead retain the list of unresolved edges.
    unresolved = report.get("unresolved_binding_edges")
    failures = ("binding_edge_failures", "out_of_horizon_edges", "incompatible_edges",
                "unresolved_native_containment", "incremental_harm_atoms", "extra_native_harm_atoms",
                "binding_legality_failures", "benign_failures", "candidate_post_contact_departure_veto",
                "trajectory_evidence_incomplete", "right_censored_harm_ambiguity", "unverified_follower_tracking")
    return (report.get("compatible") is True and report.get("diagnostic_status") == "COMPATIBLE"
            and report.get("invalid_evidence") == []
            and (unresolved == [] or type(unresolved) is int and unresolved == 0)
            and report.get("inherited_harm_containment", "CONTAINED") == "CONTAINED"
            and all(report.get(k, []) == [] for k in failures)
            and all(k in receipt and canonical_digest(report[k]) == canonical_digest(receipt[k]) for k in (
                "total_families", "exposure_failure_families", "zero_exposure_failures", "exposure_bound",
                "common_primary_exposure_failures", "impact_interval_exposure_failures"
            ) if k in report))


def _replay_complete_dev_v44(panel, receipt):
    """Use registration's signed replay and score comparison for a complete DEV ledger."""
    cells = receipt.get("episodes", {})
    if len(cells) != _DEV[panel][0] * len(_regimes(panel)) or not all(
            "emergency_candidate_identity_witness" in cell
            and cell.get("edges", {}).keys() == _direct_pairs(_CANDIDATE_44).keys()
            and (cell.get("regime") not in ("N", "R") or "burden" in cell)
            for cell in cells.values()):
        return
    families = {key.split("/")[0]: cell["family_uid"] for key, cell in cells.items()}
    if len(families) != _DEV[panel][0]:
        raise ValueError("incomplete DEV ledger")
    # Before registration the receipt has no selection manifest. Recover the
    # same per-root limits from the independent, protocol-pinned design.
    path = screen.PROJECT / "docs/hegel_contingency/turn16_receipts/t16_stage1b_manifest_v4_2.json"
    try:
        manifest = screen.read_document(path)
    except OSError as exc:
        raise ValueError("missing Stage 1B design") from exc
    if not selection_v4._seal_matches(manifest, _READINESS["geometry_manifest_sha256"]):
        raise ValueError("unregistered Stage 1B design")
    reg = dict(selection_manifest=manifest, protocol_version=OVERLAY_PROTOCOL_V4_4_VERSION)
    limits = _compact_limits_v43(reg, panel, families)
    roster = _matched_roster(_SPEC_4, receipt["policy_seals"])
    _verified_panel(receipt["selection_public_key"], panel, roster, encode_msg(families), encode_msg(receipt),
                    encode_msg(limits))


def ready_for_stage_1b_registration(panels, *, geometry_commitment_sha256=_READINESS["geometry_commitment_sha256"],
                                    return_reasons=False):
    """Verify projected DEV evidence and replay any complete signed ledgers."""
    reasons = []
    try:
        panels = _dev_panels_v44(panels)
    except _ERRORS:
        panels = {}
        reasons.append("dev_panel_coverage")
    fields = ("candidate_policy_seal", "parent_policy_seal", "reference_policy_seals", "policy_seals", "executable_commit",
              "runtime_dependency_digest", "native_backend_seal", "protocol_digest", "selection_public_key",
              "follower_cohort")
    for panel, receipt in panels.items():
        try:
            _verify_signature(receipt, receipt)
            if (receipt.get("protocol_version") != OVERLAY_PROTOCOL_V4_4_VERSION
                    or receipt.get("protocol_digest") != OVERLAY_PROTOCOL_V4_4_DIGEST
                    or receipt.get("diagnostic_only", False) is not False or "archived_scene_sensor_coverage" in receipt):
                reasons.append(panel + ".protocol")
            for field in fields:
                if (not receipt.get(field)
                        or receipt[field] != panels["discover"].get(field)):
                    reasons.append(panel + "." + field)
            if receipt.get("status") != _QUALIFIED:
                reasons.append(panel + ".status")
            if (receipt.get("invalid_evidence") != []
                    or any(arm["censoring"]["right_censored"] for cell in receipt.get("episodes", {}).values()
                           for arm in cell["arms"].values())):
                reasons.append(panel + ".invalid_evidence")
            if receipt.get("inherited_harm_containment") != "CONTAINED":
                reasons.append(panel + ".inherited_harm_containment")
            if receipt.get("post_contact_departure_vetoes", []) != []:
                reasons.append(panel + ".post_contact_departure_vetoes")
            exposure_reports = [(panel, receipt)]
            for field in ("common_primary_cert_compatibility", "final_panel_compatibility_v4_4"):
                report = receipt.get(field, {})
                if not _compatible_dev_report_v44(report, receipt):
                    reasons.append(panel + "." + field)
                else:
                    exposure_reports.append((panel + "." + field, report))
            try:
                episodes, endpoints = _check_readiness_inventory_v44(panel, receipt)
            except _ERRORS:
                reasons.append(panel + ".attempt_inventory")
            else:
                try:
                    _check_readiness_counts_v44(receipt, episodes, [r for _, r in exposure_reports], endpoints)
                    _replay_complete_dev_v44(panel, receipt)
                except _ERRORS:
                    reasons.append(panel + ".summary_counts")
            limit = _SPEC_4["certification"]["max_exposure_harm"]
            for path, report in exposure_reports:
                if report.get("dev_coupling_and_zero_harm_compatible", True) is not True:
                    reasons.append(path + ".dev_coupling_and_zero_harm_compatible")
                if report.get("max_exposure_harm", limit) != limit:
                    reasons.append(path + ".max_exposure_harm")
                if "coupling_failure_ucb_95" in report:
                    alias = report["coupling_failure_ucb_95"]
                    if (type(alias) not in (int, float) or not 0 <= alias <= limit
                            or alias != report.get("exposure_failure_ucb_95", receipt.get("exposure_failure_ucb_95"))):
                        reasons.append(path + ".coupling_failure_ucb_95")
                if path != panel and "exposure_bound_compatible" not in report and "exposure_failure_ucb_95" not in report:
                    continue
                if report.get("exposure_bound_compatible") is not True:
                    reasons.append(path + ".exposure_bound_compatible")
                upper = report.get("exposure_failure_ucb_95")
                if type(upper) not in (int, float) or not 0 <= upper <= limit:
                    reasons.append(path + ".exposure_failure_ucb_95")
            if receipt.get("attempt_history_valid") is not True:
                reasons.append(panel + ".attempt_history_valid")
            for field in ("unresolved_binding_edges", "LostT1"):
                if type(receipt.get(field)) is not int or receipt[field] != 0:
                    reasons.append(panel + "." + field)
            for field in ("incremental_harm_atoms", "extra_native_harm_atoms", "failed_gates", "illegal_episodes",
                          "candidate_post_contact_departure_veto"):
                if receipt.get(field) != []:
                    reasons.append(panel + "." + field)
            for field in ("binding_edge_failures", "lost_parent_episodes", "common_benign_noncompletion",
                          "candidate_benign_noncompletion", "unsafe_benign_episodes"):
                if receipt.get(field, []) != []:
                    reasons.append(panel + "." + field)
            for field, limit in (("c_n", "eps_n"), ("c_r", "eps_r")):
                value = receipt.get(field)
                if type(value) not in (int, float) or not 0 <= value <= _SPEC_4["burden"][limit]:
                    reasons.append(panel + "." + field)
        except _ERRORS:
            reasons.append(panel + ".invalid_signature_or_receipt")
    try:
        committed = selection_v4._committed_geometry_evidence_v4(_READINESS["geometry_manifest_sha256"])
        if committed["sha256"] != geometry_commitment_sha256:
            reasons.append("geometry_commitment_sha256")
    except _ERRORS:
        reasons.append("missing_geometry_commitment")
    return (not reasons, reasons) if return_reasons else not reasons


def _require_ready_v44(receipts):
    ready, reasons = ready_for_stage_1b_registration(receipts, return_reasons=True)
    if not ready:
        raise ValueError("not ready for Stage 1B registration: " + ", ".join(reasons))


def build_overlay_registration_v4(
    selection_manifest, *, stage, selection_public_key, active_seals, executable_commit,
    runtime_dependency_digest, native_backend_seal, dev_qualification_receipts, follower_cohort,
    external_geometry_replay_receipt=None, external_geometry_replay_digest=None,
    official_xmls=None, xodr_by_town=None, expected_excluded_digests=None,
    downstream_cohort_pins=None, dev_qualification_receipt_digests=None, dev_attempt_inventory_digest=None,
    dev_stress_manifest_pin=None, protocol_version=OVERLAY_PROTOCOL_V4_2_VERSION,
):
    """Bind the Stage 1B design, canonical_geometry_receipt_v4 output and signed DEV panels."""
    spec, digest = _protocol(protocol_version)
    if spec is _SPEC_4:
        dev_qualification_receipts = _dev_panels_v44(dev_qualification_receipts)
        _require_ready_v44(dev_qualification_receipts)
    names = _matched_roster(spec, active_seals)
    doc = screen.read_document(selection_manifest)
    projection = project_selection_manifest_v4(doc, stage=stage, official_xmls=official_xmls,
                                              xodr_by_town=xodr_by_town,
                                              expected_excluded_digests=expected_excluded_digests)
    if not isinstance(external_geometry_replay_receipt, dict):
        raise ValueError("missing v4/2 external geometry replay receipt")
    geometry = deepcopy(external_geometry_replay_receipt)
    if external_geometry_replay_digest is None:
        external_geometry_replay_digest = geometry.get("sha256")
    if stage == "1B" and projection["stage_mode"] not in spec["stage_1b_designs"]:
        raise ValueError("unregistered Stage 1B design for " + protocol_version)
    backend = dict(native_backend_seal)
    backend.setdefault("shared_object_sha256", backend.get("compiled_binary_sha256"))
    reg = dict(schema=spec["registration"], protocol_version=protocol_version,
               protocol_digest=digest, stage=stage, automatic_stage3=False,
               adjudicator_version=spec["adjudicator_version"], roster=list(names), **_registration_contract(spec),
               active_seals=dict(active_seals), selection_public_key=selection_public_key, follower_cohort=follower_cohort,
               executable_commit=executable_commit, runtime_dependency_digest=runtime_dependency_digest,
               native_backend_seal=backend, external_geometry_replay_receipt=geometry,
               selection_manifest=deepcopy(doc), dev_stress_manifest_pin=dict(_STRESS_PIN),
               geometry_evidence_bundle=selection_v4.geometry_evidence_bundle_v4(geometry),
               external_geometry_replay_digest=external_geometry_replay_digest, **_geometry_bindings(doc, projection))
    certification.verify_geometry_replay_v4(reg, selection_manifest=doc)
    reg.update(_policy_pins(active_seals, spec.get("candidate", _V)))
    reg["dev_qualification_receipts"] = deepcopy(dev_qualification_receipts)
    if spec is not _SPEC:
        receipts = reg["dev_qualification_receipts"]
        if not isinstance(receipts, dict) or not isinstance(receipts.get("discover"), dict):
            raise ValueError("missing v4/3 DEV tree artifact evidence")
        reg["tree_artifacts"] = dict(_tree_artifacts(receipts["discover"]))
    reg.update(_dev_bindings(reg))
    for field, supplied in (("downstream_cohort_pins", downstream_cohort_pins),
                            ("dev_stress_manifest_pin", dev_stress_manifest_pin),
                            ("dev_qualification_receipt_digests", dev_qualification_receipt_digests),
                            ("dev_attempt_inventory_digest", dev_attempt_inventory_digest)):
        if supplied is not None and reg[field] != supplied:
            raise ValueError("unregistered " + field)
    return validate_overlay_registration_v4(reg)


def validate_overlay_registration_v4(registration, selection_manifest=None, *, official_xmls=None,
                                     xodr_by_town=None, expected_excluded_digests=None):
    reg = screen.read_document(registration)
    if not isinstance(reg, dict) or "protocol_version" not in reg:
        raise ValueError("invalid v4/2 registration or missing prospective protocol version")
    spec, digest = _protocol(reg["protocol_version"])
    contract = _registration_contract(spec)
    fields = {"schema", "protocol_version", "protocol_digest", "stage", "automatic_stage3", "roster",
              "active_seals", "selection_public_key", "manifest_sha256", "stage_manifest_digest", "follower_cohort",
              "adjudicator_version", "executable_commit", "runtime_dependency_digest", "native_backend_seal",
              "candidate_policy_seal", "parent_policy_seal", "reference_policy_seals", "geometry_manifest_digest",
              "geometry_evidence_bundle", "geometry_inventory_digest",
              "external_geometry_replay_receipt", "external_geometry_replay_digest",
              "dev_qualification_receipts", "dev_qualification_receipt_digests",
              "dev_attempt_inventory_digest", "downstream_cohort_pins", "cert_projection_digest",
              "cert_assignment_map_digest", "selection_manifest", "stage_mode", "dev_stress_manifest_pin",
              "excluded_family_uids_digest", "root_families"}
    if spec is not _SPEC:
        fields.add("tree_artifacts")
        _tree_artifacts(reg)
    if (reg.keys() != fields | contract.keys() or reg["schema"] != spec["registration"]
            or canonical_digest({k: reg[k] for k in contract}) != canonical_digest(contract)
            or reg["protocol_digest"] != digest
            or reg["follower_cohort"] not in screen._scripts().matrix.FOLLOWER_COHORTS
            or reg["adjudicator_version"] != spec["adjudicator_version"]
            or reg["automatic_stage3"] is not False or reg["stage"] != "1B"
            or type(reg["executable_commit"]) is not str or not re.fullmatch("[0-9a-f]{40}", reg["executable_commit"])
            or reg["manifest_sha256"] != reg["geometry_manifest_digest"]
            or not isinstance(reg["selection_manifest"], dict)
            or type(reg["stage_mode"]) is not str or reg["stage_mode"] not in spec["stage_1b_designs"]):
        raise ValueError("invalid " + spec["version"].split("-")[-1] + " registration")
    if spec is not _SPEC:
        selection_v4.verify_sparse_root_bijection_v4(reg["selection_manifest"])
    if spec is _SPEC_4:
        _require_ready_v44(reg["dev_qualification_receipts"])
        if reg["manifest_sha256"] != _READINESS["geometry_manifest_sha256"]:
            raise ValueError("unregistered Stage 1B geometry")
    if reg["dev_stress_manifest_pin"] != _STRESS_PIN:
        raise ValueError("wrong v4/2 DEV-Stress manifest pin")
    seals, backend, pins = reg["active_seals"], reg["native_backend_seal"], reg["downstream_cohort_pins"]
    if (not all(isinstance(d, dict) for d in (seals, backend, pins, reg["root_families"]))
            or set(pins) != {_REPLICATE, _CONFIRM, _COHORT}
            or any(backend.get(k) != v for k, v in _SPEC["backend"].items())
            or backend.get("fallback_allowed", False) is not False
            or backend.get("shared_object_sha256") != backend.get("compiled_binary_sha256")):
        raise ValueError("invalid v4/2 backend or cohort pins")
    native = _worker_backend(reg)
    if native.pop("backend_seal_digest", None) != canonical_digest(native):
        raise ValueError("invalid native backend seal digest")
    for digest in (*pins.values(), backend.get("shared_object_sha256"), reg["manifest_sha256"],
                   reg["stage_manifest_digest"], reg["selection_public_key"], reg["runtime_dependency_digest"],
                   reg["external_geometry_replay_digest"], reg["cert_projection_digest"], reg["excluded_family_uids_digest"]):
        _digest(digest)
    names = _matched_roster(spec, seals)
    if (reg["roster"] != list(names)
            or any(reg[k] != v for k, v in _policy_pins(seals, spec.get("candidate", _V)).items())
            or not ed25519_valid_public_key(bytes.fromhex(reg["selection_public_key"]))
            or len(set(pins.values()) | {reg["manifest_sha256"]}) != 4):
        raise ValueError("invalid v4/2 policy, cohort or Ed25519 identity")
    counts = {_SELECT: sum(spec["stage_1b_designs"][reg["stage_mode"]]["strata"].values()), **spec["downstream_families"],
              **{p: _DEV[p][0] // 4 for p in _DEV_SOURCES}}
    if reg["root_families"].keys() != counts.keys():
        raise ValueError("missing v4/2 stage assignment")
    seen = set()
    for stage, n in counts.items():
        mapping = reg["root_families"][stage]
        if (not isinstance(mapping, dict) or len(mapping) != n * 4
                or any(type(uid) is not str or not re.fullmatch("0|[1-9][0-9]*", uid)
                       or type(f) is not str or not f.strip()
                       for uid, f in mapping.items())
                or set(Counter(mapping.values()).values()) != {4} or seen.intersection(mapping.values())):
            raise ValueError("overlapping or incomplete stage families")
        seen.update(mapping.values())
    certification.verify_geometry_replay_v4(reg)
    if any(reg[k] != v for k, v in _dev_bindings(reg).items()):
        raise ValueError("unregistered DEV receipt or attempt inventory")
    if selection_manifest is not None:
        _stage_roots(reg, _SELECT, screen.read_document(selection_manifest), official_xmls=official_xmls,
                     xodr_by_town=xodr_by_town, expected_excluded_digests=expected_excluded_digests)
    elif any(p is not None for p in (official_xmls, xodr_by_town, expected_excluded_digests)):
        raise ValueError("missing selection manifest for external replay")
    return reg


verify_overlay_registration_v4 = validate_overlay_registration_v4


def _stage_roots(reg, partition, doc, *, official_xmls=None, xodr_by_town=None, expected_excluded_digests=None):
    if partition == _SELECT:
        projection = project_selection_manifest_v4(doc, stage=reg["stage"], official_xmls=official_xmls,
                                                  xodr_by_town=xodr_by_town,
                                                  expected_excluded_digests=expected_excluded_digests)
        if any(reg[k] != v for k, v in _geometry_bindings(doc, projection).items()):
            raise ValueError("unregistered v4/2 manifest projection")
        certification.verify_geometry_replay_v4(reg, selection_manifest=doc)
    elif partition in (_REPLICATE, _CONFIRM):
        (critical if partition == _REPLICATE else dev_manifest_v2)._verify(doc, official_xmls=official_xmls)
    elif partition == _CERT:
        if make_packet_digest(doc) != reg["cert_projection_digest"]:
            raise ValueError("certification assignment or reserve substitution")
    else:
        raise ValueError("unknown v4/2 partition")
    roots = _roots(doc, partition)
    if doc["sha256"] != _source_pin(reg, partition) or _families(roots) != reg["root_families"][partition]:
        raise ValueError("unregistered v4/2 stage assignments")
    return roots


def _source_pin(reg, partition):
    if partition == _SELECT:
        return reg["geometry_manifest_digest"]
    return reg["downstream_cohort_pins"][_COHORT if partition == _CERT else partition]


def _expected(families, partition, roster):
    return {(int(uid), r, name) for uid in families for r in _regimes(partition) for name in roster}


def _raw_rows(episodes):
    """Accept a stream of named attempts or the original episode-to-panel mapping."""
    for item in episodes.items() if isinstance(episodes, Mapping) else episodes:
        if isinstance(item, Mapping):
            yield item
            continue
        key, panel = item
        if "status" in panel:
            yield key, panel
            continue
        for name, row in panel.items():
            if key != f"{row['root_id']}/{row['regime']}/{row['timing']}":
                raise ValueError("mismatched episode ID")
            yield name, row


def _needs_non_gear_prefixes_v44(receipt, left, right):
    return (_first_applied_diff_v44(receipt) is not None or _first_gear_diff_v44(receipt) is not None
            or left["ticks"] != right["ticks"]
            or receipt["reason"] == "post_contact_numerical_divergence")


def _matched_cell_v4(panel, family, regime, roster, pairs, spec, *, archived=False):
    """Match complete named arms before reconstructing any decision endpoint."""
    candidate = spec.get("candidate", _V)
    if set(panel) != set(roster):
        raise ValueError("unexpected v4 arm")
    # All /4 arm traces were just reconstructed from their own row. Avoid
    # re-encoding every corridor and trigger list for each matched comparison.
    identities = {obs.scenario if spec is _SPEC_4 and isinstance(obs, screen._PhysicalTraceV44)
                  else screen._scenario_identity_v4(row) for row, obs, _ in panel.values()}
    if len(identities) != 1 or None in identities:
        raise ValueError("unmatched scenario or exogenous world")
    for extra in panel.keys() - spec["selection"]["roster"]:
        panel[_B][1].fifo.require_symmetric(panel[extra][1].fifo)
    reconstruct = (screen._reconstruct_validated_edge_v44 if spec is _SPEC_4
                   else screen._reconstruct_validated_edge_v4)
    edges = {k: reconstruct(panel[a][0], panel[b][0], panel[a][1], panel[b][1]) for k, (a, b) in pairs.items()}
    cell = dict(family_uid=family, regime=regime, edges=edges, burden=None, arms={n: panel[n][2] for n in roster})
    if spec is _SPEC_4:
        for label, (a, b) in pairs.items():
            receipt = edges[label].strict_receipt
            left, right = cell["arms"][a], cell["arms"][b]
            if _needs_non_gear_prefixes_v44(receipt, left, right):
                horizon = min(left["ticks"], right["ticks"])
                tick = _first_applied_diff_v44(receipt)
                numerical_end = (edges[label].prefix_end_applied_frame
                                 if receipt["reason"] == "post_contact_numerical_divergence" else None)
                for name in (a, b):
                    _, trace, arm = panel[name]
                    trace.bind_non_gear_prefixes(arm, horizon, tick, prefix_verified=receipt["prefix_verified"],
                                                 numerical_end=numerical_end, gear=_first_gear_diff_v44(receipt))
        cell["emergency_candidate_identity_witness"] = screen._identity_witness_from_traces_v44(
            panel[_M][0], panel[candidate][0], panel[_M][1], panel[candidate][1])
        key = f"{panel[_B][0]['root_id']}/{regime}/exogenous"
        joint = evaluate_episode_joint_containment_v44(key, cell, archived=archived)
        cell.update(_departure_v44(cell, joint))
        cell["joint_harm_containment"] = joint["status"]
    if regime in ("N", "R"):
        for trial in (candidate, "V4.2"):
            if trial != candidate and (spec is _SPEC or trial not in panel):
                continue
            burden = paired_observed_horizon_burden_diagnostics(
                panel[_B][0], panel[trial][0], include_legacy_components=spec is not _SPEC,
                use_task_horizon=spec is _SPEC_4)
            if spec is not _SPEC:
                burden["full_horizon_scalar"] = burden["paired_observed_horizon_burden"]
            cell["burden" if trial == candidate else "v42_comparator_burden"] = burden
    return cell


def _collect(reg, partition, roots, episodes, *, attempt_manifest=None):
    """Release raw trajectories as soon as a matched cell can be reconstructed."""
    matrix = screen._scripts().matrix
    roster = _roster(reg, partition)
    spec, _ = _protocol(reg.get("protocol_version", OVERLAY_PROTOCOL_V4_2_VERSION))
    candidate = spec.get("candidate", _V)
    pairs = _pairs(partition, candidate)
    pending, ledger, seals = {}, {}, {}
    plans, tree_workers = {}, {}
    pins = _attempt_pins(reg, partition)
    artifacts = reg.get("tree_artifacts")
    sources = screen.source_hashes_at(screen.PROJECT, None)

    def validate_attempt(name, row):
        # Even a startup failure before reset belongs to its registered acquisition.
        if screen._validate_protocol_declarations_v4(row, **pins) != pins:
            raise ValueError("unexpected v4 registration_digest before registration")
        matrix._check_follower_v4(row, reg["follower_cohort"])
        root = roots[str(row["root_id"])]
        if spec is _SPEC_4 and row["status"] != "PASS":
            if row.get("root", {}).get("criticality_profile") != root.get("criticality_profile"):
                raise ValueError("unregistered v4/4 attempt scenario")
            if (row["run"]["decisions"] and name in reg.get("active_seals", {})
                    and "sources" not in row.get("seal", {})):
                raise ValueError("missing worker plan on interrupted v4/4 trajectory")
        for source in (row, row.get("root", {}), row.get("run") or {}):
            if any(source[k] != root[k] for k in ("partition", "source_manifest_digest", "root_id",
                                                  "mechanism", "family_uid", "variant_uid") if k in source):
                raise ValueError("mismatched v4/2 attempt provenance")
        if "seal" in row:
            if name not in plans and row["seal"]["sources"] != sources:
                raise ValueError("unregistered v4/2 executable sources")
            if plans.setdefault(name, row["seal"]) != row["seal"]:
                raise ValueError("inconsistent v4/2 attempt policy")

    def ingest(name, row, *, physical_prefix=None):
        nonlocal artifacts
        uid, regime = row["root_id"], row["regime"]
        root = roots[str(uid)]
        obs, arm, seal = _arm_evidence(matrix, reg, name, row, root, regime, attempt_pins=pins,
                                       physical_prefix=physical_prefix)
        if spec is not _SPEC:
            if not arm["follower_tracking_ok"]:
                raise ValueError("unverified_follower_tracking")
            if name not in screen.COMPARATORS:
                current = _tree_artifacts(arm)
                if artifacts is not None and artifacts != current:
                    raise ValueError("v4/3 tree roles must share the same tree and support artifacts")
                artifacts = current
                if partition in _DEV and name not in tree_workers:
                    run = row["run"]
                    keys = ("config", "native_backend", "prior_sha256", "authority_mode", "settings_digest")
                    reset = dict(current, include_lane_geometry=True, **{k: run[k] for k in keys})
                    tree_workers[name] = deepcopy(dict(reset=reset, plan=row["seal"]))
        elif partition == _CERT:
            arm["follower_tracking_ok"] = row["metrics"]["follower_tracking_ok"]
        seals[name] = seal
        episode = f"{uid}/{regime}/exogenous"
        panel = pending.setdefault(episode, {})
        panel[name] = (row, obs, arm)
        if len(panel) == len(roster):
            ledger[episode] = _matched_cell_v4(panel, root["family_uid"], regime, roster, pairs, spec)
            del pending[episode]
        return arm

    accepted, inventory, digest = screen.reconcile_attempt_history_v4(
        _raw_rows(episodes), _expected(roots, partition, roster), transform_pass=ingest,
        validate_attempt=validate_attempt, attempt_manifest=attempt_manifest,
        use_physical_prefix=spec is _SPEC_4, **pins)
    for record in inventory:
        if record["status"] == "PASS":
            key = record["root_id"], record["regime"], record["arm"]
            accepted[key]["trajectory_digest"] = record["row_digest"]
            if "referenced_prefix_digests" in record:
                accepted[key]["referenced_prefix_digests"] = deepcopy(record["referenced_prefix_digests"])
    history = dict(attempt_inventory=inventory, attempt_inventory_digest=digest)
    if spec is not _SPEC and partition in _DEV:
        history["tree_workers"] = tree_workers
    return ledger, seals, history


def _serialize(ledger):
    for cell in ledger.values():
        cell["edges"] = {k: e.to_dict() for k, e in cell["edges"].items()}
        for arm in cell["arms"].values():
            arm["contact_profile"] = arm["contact_profile"].to_dict()
    return ledger


def _edge_within_matched_horizon(edge, left, right):
    len_a, len_b = left["ticks"], right["ticks"]
    matched_horizon = min(len_a, len_b)
    mismatch_limit = matched_horizon
    prefix, coupling = edge.prefix_end_applied_frame, edge.coupling
    receipt = edge.strict_receipt
    source = receipt.get("actuation_source_tick")
    if prefix is None or not 0 <= prefix <= matched_horizon:
        return False
    if receipt.get("schema") == "direct-edge-v4/4":
        if coupling.reason == "post_contact_numerical_divergence" and (
                type(receipt.get("matched_horizon")) is not int or receipt["matched_horizon"] != matched_horizon):
            return False
        if "post_drift_applied_decision_tick" in receipt:
            tick = receipt["post_drift_applied_decision_tick"]
            if (coupling.reason != "post_contact_numerical_divergence" or receipt["applied_decision_tick"] is not None
                    or type(tick) is not int or edge.first_mismatch_tick is None
                    or not edge.first_mismatch_tick <= tick < matched_horizon):
                return False
        clipped = receipt.get("clipped_ineffective_policy_diff_tick")
        if clipped is not None and (type(clipped) is not int or not 0 <= clipped < matched_horizon
                                    or coupling.reason != "no_divergence"):
            return False
        if any(receipt[k] is not None and not 0 <= receipt[k] < matched_horizon for k in (
                "selection_tick", "applied_decision_tick", "first_gear_divergence_tick", "missing_gear_tick")):
            return False
        if edge.classification == "UNRESOLVED" and coupling.reason in (
                "pre_divergence_physics_mismatch", "pre_divergence_contact_mismatch", "unmatched_prefix"):
            # N decisions produce N + 1 snapshots and callback frames, including the final applied frame.
            mismatch_limit += 1
        if coupling.reason == "unmatched_end":
            return (len_a != len_b and prefix == matched_horizon and source is None
                    and not coupling.diverged and edge.first_mismatch_tick == matched_horizon)
        if coupling.reason == "post_contact_numerical_divergence":
            return edge.first_mismatch_tick is not None and edge.first_mismatch_tick <= matched_horizon
    if coupling.reason == "unmatched_end":
        mismatch = edge.first_mismatch_tick
        if (len_a == len_b or source is not None or coupling.diverged
                or coupling.first_divergence_tick is not None or prefix != matched_horizon
                or mismatch is None or mismatch != coupling.coupling_failure_tick):
            return False
        # A policy difference can still be in the FIFO when the shorter arm ends.
        kind = receipt.get("divergence_kind")
        return ((kind == "observation_divergence" and mismatch == matched_horizon)
                or (kind == "policy_command_divergence" and 0 <= mismatch < matched_horizon))
    if any(tick is not None and not 0 <= tick < mismatch_limit for tick in (
            edge.first_mismatch_tick, coupling.coupling_failure_tick)):
        return False
    if any(tick is not None and not 0 <= tick < matched_horizon for tick in (coupling.first_divergence_tick, source)):
        return False
    if coupling.diverged:
        # The prefix ends at the physical divergence tick. With FIFO lag the
        # policy can diverge earlier, and the application frame is tick + 1.
        return (coupling.first_divergence_tick <= prefix < matched_horizon
                and coupling.first_divergence_applied_frame == prefix + 1)
    return coupling.reason != "no_divergence" or (
        prefix == len_a == len_b and all(left[k] == right[k] for k in ("completed", "timeout", "legal")))


def _replay_edge(data, left, right, *, v44=False, observed_contacts=None):
    edge = DirectEdgeEvidenceV4.from_dict(data)
    if not _edge_within_matched_horizon(edge, left, right):
        raise ValueError("edge outside matched v4/2 horizons")
    return _verify_edge_endpoints(edge, left, right, v44=v44, observed_contacts=observed_contacts)


def _verify_command_commitments_v44(receipt, left, right, end):
    """Bind the first command and gear differences even when causal attribution failed."""
    for arm in (left, right):
        screen._check_empty_prefixes_v44(arm)
        _digest(arm.get("applied_commands_digest"))
        _digest(arm.get("applied_without_gear_digest"))
    same_commands = left["applied_commands_digest"] == right["applied_commands_digest"]
    same_non_gear = left["applied_without_gear_digest"] == right["applied_without_gear_digest"]
    same_length = left["ticks"] == right["ticks"]
    numerical = receipt["reason"] == "post_contact_numerical_divergence"
    tick, gear = _first_applied_diff_v44(receipt), _first_gear_diff_v44(receipt)
    terminal = receipt["prefix_verified"] and end == left["ticks"] == right["ticks"]
    if ((receipt["reason"] == "no_divergence" or terminal)
            and screen._missing_actor_roles_v44(left) != screen._missing_actor_roles_v44(right)):
        raise ValueError("terminal prefix contradicts missing actor roles")
    if receipt["prefix_verified"] and receipt["reason"] == "no_divergence":
        for arm in (left, right):
            _digest(arm.get("observation_feedback_digest"))
        if not same_commands or not same_non_gear or any(
                left.get(k) != right.get(k) for k in ("ticks", "completed", "timeout", "legal", "safe",
                                                      "geometric_completed", "follower_tracking_ok",
                                                      "observation_feedback_digest")):
            raise ValueError("no divergence contradicts command commitments, observations or outcomes")
    if tick is not None and (same_commands or same_length and same_non_gear):
        raise ValueError("applied divergence contradicts command commitments")
    error = "post-drift or applied decision contradicts matched command commitments"
    if tick is None and same_length and not same_non_gear:
        raise ValueError(error)
    if (gear is not None and same_commands or same_length and tick is None and gear is None and not same_commands
            or receipt["reason"] == "unmatched_end" and (gear is not None or tick is not None)):
        raise ValueError("gear divergence contradicts matched command commitments")
    if not _needs_non_gear_prefixes_v44(receipt, left, right):
        return

    horizon = min(left["ticks"], right["ticks"])

    def proof(arm, field, index):
        values = arm.get(field)
        if not isinstance(values, Mapping) or str(index) not in values:
            raise ValueError(error)
        value = values[str(index)]
        _digest(value)
        return value

    matched = []
    for arm in (left, right):
        digest = proof(arm, "compact_non_gear_prefixes", horizon)
        if arm["ticks"] == horizon and digest != arm["applied_without_gear_digest"]:
            raise ValueError(error)
        matched.append(digest)
    if (matched[0] == matched[1]) != (tick is None):
        raise ValueError(error)
    # The complete command commitment uses the streaming checkpoint encoding.
    # Compare the two packet prefixes to each other on their common clock.
    first = min(t for t in (tick, gear, horizon) if t is not None)
    required = {str(first), str(horizon)}
    if gear == first:
        required.add(str(gear + 1))
    applied_a, applied_b = (arm.get("compact_applied_prefixes", {}) for arm in (left, right))
    shared = applied_a.keys() & applied_b.keys()
    if not required <= shared:
        raise ValueError(error)
    for key in shared:
        if (applied_a[key] == applied_b[key]) != (int(key) <= first):
            raise ValueError("gear-inclusive compact_applied_prefixes contradict matched command commitments")
    if numerical:
        for arm in (left, right):
            _digest(arm.get("observation_feedback_digest"))
        # Only observed feedback drift shortens this prefix. A physical-only
        # mismatch can leave the entire observation and command tapes intact.
        if same_length:
            same_observations = left["observation_feedback_digest"] == right["observation_feedback_digest"]
            if (same_observations != (end == horizon)
                    or same_observations and same_commands and all(
                        left[k] == right[k] for k in ("actor_states_digest", "physical_callbacks_digest"))):
                raise ValueError("numerical divergence boundary contradicts the retained evidence")
        applied_before_end = [proof(arm, "compact_applied_prefixes", end) for arm in (left, right)]
        if applied_before_end[0] != applied_before_end[1] or end > first:
            raise ValueError("earlier gear difference contradicts numerical divergence boundary")
        # A proof at k includes the observation at k but stops before its
        # feedback. At end itself either part may be the first mismatch.
        obs_a, obs_b = (arm.get("compact_observation_prefixes", {}) for arm in (left, right))
        for key in obs_a.keys() & obs_b.keys():
            k = int(key)
            if k != end and (obs_a[key] == obs_b[key]) != (k < end):
                raise ValueError("observation prefixes contradict numerical divergence boundary")
    if tick is not None:
        before = [proof(arm, "compact_non_gear_prefixes", tick) for arm in (left, right)]
        at = [proof(arm, "compact_non_gear_ticks", tick) for arm in (left, right)]
        if before[0] != before[1] or at[0] == at[1]:
            raise ValueError(error)
        if not receipt["prefix_verified"]:
            return
        # The observation at the applied tick precedes that decision's effect.
        obs_left, obs_right = (proof(arm, "compact_observation_prefixes", tick) for arm in (left, right))
        if (obs_left != obs_right) != numerical:
            raise ValueError("observation prefixes contradict the applied divergence reason")
        applied_before = [proof(arm, "compact_applied_prefixes", tick) for arm in (left, right)]
        if not numerical and applied_before[0] != applied_before[1]:
            raise ValueError("earlier gear difference contradicts verified applied divergence")


def _verify_callback_prefix_v44(edge, receipt, callbacks):
    """Compare both callback channels up to the physical effect or common-primary boundary."""
    stop = screen._callback_stop_v44(receipt["effective_state_frame"], edge.common_primary_tick)
    if edge.classification == "COMMON_PRIMARY_ONLY":
        stop = max(stop or 0, receipt["contact_frame"] + 1, edge.first_mismatch_tick)
    if (receipt["reason"] == "no_divergence" and callbacks[0] != callbacks[1]
            or screen.first_contact_mismatch_v44(*callbacks, stop=stop) is not None):
        raise ValueError("compact physical callback direction/prefix mismatch")


def _verify_edge_endpoints(edge, left, right, *, v44=False, observed_contacts=None, archived=False):
    """Check the permissions and contact clock against this episode's two arms."""
    from .receipts import build_direct_edge_evidence_v44

    receipt = edge.strict_receipt
    if (receipt.get("schema") == "direct-edge-v4/4") != v44:
        raise ValueError("mixed direct edge version")
    if v44:
        callbacks = [screen._endpoint_callbacks_v44(arm, archived=archived) for arm in (left, right)]
        expected_missing = any(len(e[4]) != 3 for tape in callbacks for e in tape)
        if receipt["missing_contact_impulse"] is not expected_missing:
            raise ValueError("missing_contact_impulse contradicts retained callbacks")
        if observed_contacts is not None and any(
                observed_contacts[arm["attempt_uid"]] != tape for arm, tape in zip((left, right), callbacks)):
            raise ValueError("compact physical callback direction/prefix mismatch")
        _verify_command_commitments_v44(receipt, left, right, edge.prefix_end_applied_frame)
        if observed_contacts is None:
            # Standalone comparisons may carry proofs from other edges.
            # Signed episode replay checks all pairs together in chronology order.
            tick = _first_applied_diff_v44(receipt)
            limit = min(left["ticks"], right["ticks"]) if tick is None else tick
            _verify_shared_commitments_v44({0: left, 1: right}, {(0, 1): limit},
                                           edge_proofs=((0, 1, edge),), archived=archived)
    if v44 and receipt["prefix_verified"]:
        if receipt["reason"] == "post_contact_numerical_divergence":
            if not _edge_within_matched_horizon(edge, left, right):
                raise ValueError("post-drift applied decision outside matched horizon")
        # The profile retains scalar norms only. Rebind every vector to its
        # arm before comparing both channels up to the same causal boundary.
        _verify_callback_prefix_v44(edge, receipt, callbacks)
        if ("clipped_ineffective_policy_diff_tick" in receipt
                and any(left[k] != right[k] for k in ("physical_evidence_digest", "actor_states_digest",
                                                      "applied_commands_digest", "physical_callbacks_digest"))):
            raise ValueError("ineffective selection contradicts physical evidence")
    build = build_direct_edge_evidence_v44 if v44 else build_direct_edge_evidence_v4
    rebuilt = build(
        strict_receipt=receipt, scenario_identity_match=True,
        observations_match=True, earlier_scene_contact_mismatch=False,
        ref_contact=left["contact_profile"], cand_contact=right["contact_profile"],
        ref_safe=left["safe"], cand_safe=right["safe"],
        prefix_end_applied_frame=edge.prefix_end_applied_frame, first_mismatch_tick=edge.first_mismatch_tick)
    if edge != rebuilt:
        raise ValueError("inconsistent v4/2 endpoint evidence")
    return edge


def _verify_burden_commitments_v44(burden, base, trial, paired):
    """The telemetry charges only differences on the paired task horizon."""
    def same_tape(field):
        return (base["ticks"] == trial["ticks"] and base.get(field) is not None
                and base[field] == trial.get(field))

    def same_prefix(field, length):
        left, right = base.get(field, {}), trial.get(field, {})
        return any(int(k) >= length and left[k] == right[k] for k in left.keys() & right.keys())

    # Full commitments include the post-task follow-up. Matching any longer
    # prefix also proves equality through the last paired control.
    if (same_tape("applied_without_gear_digest") or same_tape("applied_commands_digest")
            or same_prefix("compact_non_gear_prefixes", paired) or same_prefix("compact_applied_prefixes", paired)):
        if any(burden[k] != 0. for k in ("C_brake", "C_steer", "legacy_brake_sum", "legacy_steer_sum",
                                         "post_prehistory_brake_sum", "post_prehistory_steer_sum", "legacy_effort")):
            raise ValueError("nonzero burden effort on identical command prefixes")
    # An observation proof at k includes the speed at k. The fixed window
    # charges missing trial samples even when all observed speeds were equal.
    if (same_tape("observation_feedback_digest") or same_tape("actor_states_digest")
            or same_prefix("compact_observation_prefixes", paired - 1)):
        if burden["C_progress"] != 0. or paired >= 157 and burden["legacy_speed_deficit"] != 0.:
            raise ValueError("nonzero speed deficit on identical observations")


def _replay_burden(burden, base, trial, amended, *, v44=False):
    clock = "task_terminal_tick" if v44 else "ticks"
    if (burden["base_ticks"] != base[clock] or burden["candidate_ticks"] != trial[clock]
            or burden["completed"] is not trial["completed"] or burden["timeout"] is not trial["timeout"]
            or trial["completed"] is not (burden["geometric_completed"] and burden["follower_tracking_ok"])
            or burden["C_completion"] != float(not trial["completed"])):
        raise ValueError("inconsistent benign completion diagnostics")
    if amended:
        paired = min(base[clock], trial[clock])
        numbers = ("C_progress", "C_brake", "C_steer", "legacy_profile_burden", "full_horizon_scalar",
                   "paired_observed_horizon_burden", "legacy_speed_deficit", "legacy_effort",
                   "legacy_brake_sum", "legacy_steer_sum", "post_prehistory_brake_sum", "post_prehistory_steer_sum")
        if any(type(burden.get(k)) not in (float, int) or not isfinite(burden[k]) or burden[k] < 0 for k in numbers):
            raise ValueError("invalid v4/3 burden components")
        if v44:
            _verify_burden_commitments_v44(burden, base, trial, paired)
        deficit, legacy = burden["legacy_speed_deficit"], burden["legacy_profile_burden"]
        # The shorter window's nonnegative speed losses are a prefix of the longer one's.
        difference = deficit - burden["C_progress"] * (paired / 157.)
        if (legacy != deficit + burden["legacy_effort"]
                or paired <= 157 and difference < -1e-12
                or paired >= 157 and difference > 1e-12):
            raise ValueError("inconsistent v4/3 legacy burden")
        # The legacy numerator charges control effort only during the 70-tick approach.
        pre, post = min(70, paired), max(0, paired - 70)
        brake, steer = burden["C_brake"] * paired, burden["C_steer"] * paired
        b0, s0 = burden["legacy_brake_sum"], burden["legacy_steer_sum"]
        b1, s1 = burden["post_prehistory_brake_sum"], burden["post_prehistory_steer_sum"]
        minimum = max(0., brake - post) / 157. + max(0., steer - 2 * post) / 157.
        if (b0 > pre or s0 > 2 * pre or b1 > post or s1 > 2 * post
                or abs(brake - (b0 + b1)) > 1e-11 or abs(steer - (s0 + s1)) > 1e-11
                or abs(burden["legacy_effort"] - (b0 + s0) / 157.) > 1e-12
                or burden["legacy_effort"] < minimum - 1e-12):
            raise ValueError("infeasible v4/3 legacy effort or control sums")
        scalar = burden["C_progress"] + burden["C_brake"] + burden["C_steer"]
        if (burden["follower_tracking_ok"] is not trial["follower_tracking_ok"]
                or burden["paired_ticks"] != paired or burden["unmatched_base_ticks"] != base[clock] - paired
                or burden["unmatched_candidate_ticks"] != trial[clock] - paired
                or burden["full_horizon_scalar"] != scalar or burden["paired_observed_horizon_burden"] != scalar):
            raise ValueError("inconsistent v4/3 full-horizon burden")


def _scene_clock_matches(arm, attempt):
    """Bind the first rear contact to the complete signed scene log, in either direction."""
    events = arm.get("scene_contact_events", [])
    if type(events) is not list or len(events) != attempt.get("raw_scene_callbacks", attempt["scene_contacts"]):
        return False
    first = None
    for event in events:
        if type(event) is not list or len(event) != 3:
            return False
        frame, actor, other = event
        if (type(frame) is not int or not arm["observation_start_frame"] <= frame <= arm["terminal_frame"]
                or type(actor) is not str or not actor or actor == "ego" or type(other) is not str or not other):
            return False
        if "rear" in (actor, other) and (first is None or frame < first):
            first = frame
    return arm.get("rear_first_scene_contact_frame") == first == attempt.get("rear_first_scene_contact_frame")


def _compact_limits_v43(reg, partition, families):
    """Recover the writer's physics and lane envelope from the registered assignment."""
    doc = reg["selection_manifest"]
    if partition != _SELECT:
        sources = doc["exclusion_sources"]
        if partition == "dev_stress":
            # Stress reorders the opened DEV families and reassigns their strata.
            selected = set(families.values())
            corridors = [c for c in sources["dev_criticality_v1"]["corridors"] if c["family_uid"] in selected]
            doc = critical.build_manifest_criticality_v1(
                corridors, excluded_manifest=sources["dev_manifest_v2"], n_dev=len(corridors), n_replication=0)
            if doc["sha256"] != _STRESS_PIN["sha256"]:
                raise ValueError("wrong DEV-Stress assignments")
        else:
            doc = sources[_SOURCES[_DEV_SOURCES.get(partition, partition)]]
            if partition == _CERT:
                doc = certification_projection_v3(doc)
    roots = _roots(doc, partition)
    if _families(roots) != families:
        raise ValueError("mismatched v4/3 compact replay assignments")
    matrix = screen._scripts().matrix
    limits = {}
    for uid, root in roots.items():
        # The compact arm has no nearest waypoint index. A varying-width
        # corridor can only rule out displacements beyond its widest sample.
        widths = [*root["upstream_extension"]["lane_widths"], *root["lane_widths"]]
        physics = matrix._root_physics(root)
        limits[uid] = (physics["rear_speed_mps"], max(widths))
        if reg.get("protocol_version") == OVERLAY_PROTOCOL_V4_4_VERSION:
            limits[uid] += (round(physics.get("actuation_delay_s", 0.) / matrix.fixtures.DT),)
    return limits


def _replay_ledger(report, partition, families, roster, limits):
    """Recompute endpoint permissions and safety summaries from signed observations."""
    version = report.get("protocol_version", OVERLAY_PROTOCOL_V4_2_VERSION)
    spec, digest = _protocol(version)
    amended = spec is not _SPEC
    v44 = spec is _SPEC_4
    if v44:
        # Signed prospective panels always require live scene coverage.
        screen._check_compact_mode_v44(report)
    candidate = spec.get("candidate", _V)
    pairs = _pairs(partition, candidate)
    if (report.get("schema") != _receipt_schema(partition, version) or report.get("protocol_digest") != digest
            or report.get("partition") != partition or candidate not in roster):
        raise ValueError("mixed v4 receipt identity")
    if amended:
        artifacts = _tree_artifacts(report)
        seals = report.get("policy_seals")
        names = (_matched_roster(spec, seals) if partition in _DEV or partition == _SELECT
                 else spec["downstream_roster"])
        if (report.get("adjudicator_version") != spec["adjudicator_version"]
                or report.get("candidate") != candidate or report.get("parent") != _P
                or tuple(roster) != names or not isinstance(seals, dict) or seals.keys() != set(names)):
            raise ValueError("mixed v4/3 receipt identity or roster")
        if partition in _DEV:
            _verify_dev_tree_workers(report, artifacts, names)
    inventory = report["attempt_inventory"]
    inventory_pins = None
    if amended and partition in _STAGES:
        _digest(report.get("registration_digest"))
        inventory_pins = dict(protocol_version=version, protocol_digest=digest,
                              registration_digest=report["registration_digest"])
    accepted = screen.validate_attempt_inventory_v4(inventory, _expected(families, partition, roster),
                                                    follower_cohort=report["follower_cohort"],
                                                    protocol_pins=inventory_pins, protocol_version=version,
                                                    episodes=report["episodes"] if v44 else None)
    if canonical_digest(inventory) != report["attempt_inventory_digest"]:
        raise ValueError("changed v4/2 attempt inventory")
    ledger = {}
    for uid, family in families.items():
        if amended:
            cruise, width, *delay = limits[uid]
        for regime in _regimes(partition):
            key = f"{uid}/{regime}/exogenous"
            cell = report["episodes"][key]
            if (cell["family_uid"] != family or cell["regime"] != regime
                    or set(cell["arms"]) != set(roster) or cell["edges"].keys() != pairs.keys()):
                raise ValueError("changed v4/2 panel assignment")
            arms, edges = {}, {}
            observed_contacts = {} if v44 else None
            for name, row in cell["arms"].items():
                attempt = accepted[int(uid), regime, name]
                profile = ContactProfile.from_dict(row["contact_profile"])
                arm = arms[name] = dict(row, contact_profile=profile)
                if amended:
                    if name not in screen.COMPARATORS and _tree_artifacts(row) != artifacts:
                        raise ValueError("mismatched v4/3 tree artifacts")
                    _verify_terminal_clock(arm, regime, report["follower_cohort"], cruise=cruise, v44=v44)
                    if v44:
                        _digest(arm["physical_evidence_digest"])
                        screen.verify_attempt_contacts_v44(arm, attempt)
                        eligible = (attempt.get("rescue_eligible", True) and profile.first_tick is not None
                                    and arm["follower_tracking_ok"] is True and not arm["censoring"]["right_censored"])
                        if arm["rescue_eligible"] is not eligible:
                            raise ValueError("rescue eligibility contradicts producer PASS")
                        # Inventory replay has joined every discard to the named PASS,
                        # its producer order, and the commitments computed from that tape.
                        proofs = attempt.get("referenced_prefix_digests", {})
                        if arm.get("referenced_prefix_digests", {}) != proofs:
                            raise ValueError("changed v4/4 pre-divergence reference commitments")
                        for t in proofs:
                            if (arm["ticks"] <= int(t) or any(
                                    arm[k] is not None and arm[k] <= int(t)
                                    for k in ("first_ego_contact_frame", "first_scene_contact_frame"))):
                                raise ValueError("invalid v4/4 pre-divergence reference contact or horizon")
                        observed_contacts[attempt["attempt_uid"]] = attempt["checkpoint"]["observed_contacts"]
                        _legality_decision_v44(arm, regime)
                        if arm["censoring"]["right_censored"] and (
                                report.get("status") != _INVALID
                                or [key, name, "right_censored_harm_ambiguity"] not in report.get("invalid_evidence", ())):
                            raise ValueError("right_censored_harm_ambiguity")
                    # The missing-actor break precedes the final footprint check.
                    lateral = arm["route_lateral_m"]
                    if (arm["legal"] and not arm["missing_actor_ids"]
                            and (lateral is None or abs(lateral) > .5 * width + .10)):
                        raise ValueError("legal v4/3 arm exceeds registered lateral bound")
                    if (row.get("follower_tracking_ok") is not True
                            or not _scene_clock_matches(arm, attempt)
                            or not screen._scripts().matrix._follower_clock_ok_v43(
                                arm, regime, profile, report["follower_cohort"], cruise=cruise)):
                        raise ValueError("unverified v4/3 follower evidence")
                if (row["attempt_uid"] != attempt["attempt_uid"] or row["trajectory_digest"] != attempt["row_digest"]
                        or profile.raw_events is None or profile.event_count != attempt["collisions"]
                        or type(row["ticks"]) is not int or not 1 <= row["ticks"] <= (350 if v44 else 310)
                        or row["safe"] and row["ticks"] < 157
                        or profile.first_tick is not None and profile.followup_ticks != max(
                            0, row["ticks"] - profile.first_tick - 1)
                        or any(type(row[k]) is not bool for k in ("safe", "legal", "completed", "timeout", "rescue_eligible"))
                        or row["completed"] and row["timeout"]
                        or row["safe"] != (row["completed"] and row["legal"] and not profile.event_count)
                        or row["rescue_eligible"] and (not profile.event_count
                                                       or amended and row["censoring"]["right_censored"])
                        or row["censoring"] != contact_censoring_metadata(profile, last_applied_frame=row["ticks"])):
                    raise ValueError("unverified v4/2 arm evidence")
                if amended and partition == _CERT:
                    issues = _final_arm_issues(name, arm, regime, candidate, v44=v44)
                    if v44 and "right_censored_harm_ambiguity" in issues:
                        # Retain the censored tape only in an explicitly invalid receipt.
                        issues.remove("right_censored_harm_ambiguity")
                    if issues:
                        raise ValueError("invalid final arm evidence: " + ", ".join(issues))
            if regime in ("N", "R"):
                _replay_burden(cell["burden"], arms[_B], arms[candidate], amended, v44=v44)
                if amended and "V4.2" in roster:
                    _replay_burden(cell["v42_comparator_burden"], arms[_B], arms["V4.2"], True, v44=v44)
            for name, (left, right) in pairs.items():
                edges[name] = _replay_edge(cell["edges"][name], arms[left], arms[right], v44=v44,
                                           observed_contacts=observed_contacts)
            ledger[key] = dict(cell, arms=arms, edges=edges)
            if v44:
                registered = delay[0] if delay else report.get("fifo_delay", report.get("actuation_delay_ticks"))
                joint = evaluate_episode_joint_containment_v44(key, ledger[key], registered_fifo_delay=registered)
                facts = dict(_departure_v44(ledger[key], joint), joint_harm_containment=joint["status"])
                if canonical_digest({k: cell[k] for k in facts}) != canonical_digest(facts):
                    raise ValueError("contradictory v4/4 joint harm or departure evidence")
    if ledger.keys() != report["episodes"].keys():
        raise ValueError("unexpected v4/2 episode")
    if amended:
        c_n, c_r = (_mean([cell["burden"]["legacy_profile_burden"] for cell in ledger.values()
                          if cell["regime"] == regime]) for regime in ("N", "R"))
        disclosures = dict(_burden_disclosures(ledger, c_n, c_r), c_n=c_n, c_r=c_r)
        if partition == _CERT:
            disclosures["historical_all_arm_completion_sensitivity"] = [
                [key, name] for key, cell in sorted(ledger.items()) for name, arm in sorted(cell["arms"].items())
                if _would_reject_completion(name, arm, cell["regime"], candidate)]
        if canonical_digest({k: report.get(k) for k in disclosures}) != canonical_digest(disclosures):
            raise ValueError("contradictory v4/3 burden or completion sensitivity")
    return ledger


@lru_cache(maxsize=8)
def _verified_panel(public_key, partition, roster, families_json, receipt_json, limits_json):
    """Cache only exact immutable wire bytes. Any changed input requires new signature and score checks."""
    receipt = decode_msg(receipt_json)
    _verify_signature(dict(selection_public_key=public_key), receipt)
    families = decode_msg(families_json)
    ledger = _replay_ledger(receipt, partition, families, roster, decode_msg(limits_json))
    version = receipt.get("protocol_version", OVERLAY_PROTOCOL_V4_2_VERSION)
    score = _score(ledger, partition, expected_roots=families, protocol_version=version)
    if (score["status"] != _passed(partition, version)
            or canonical_digest({k: receipt.get(k) for k in score}) != canonical_digest(score)):
        raise ValueError("failed or contradictory " + version + " " + partition + " evidence")
    verified_fields = set(score)
    if partition in _DEV and version in _FROZEN_PROTOCOLS:
        verified_fields.add("tree_workers")
    if partition == _CERT and version in _FROZEN_PROTOCOLS:
        certification._verify_compact_certification_v4(receipt, ledger, score)
        verified_fields.update(("incremental_certification", "cert_allocation", "W_net"))
    return canonical_digest(receipt), frozenset(verified_fields)


def _verify_panel(reg, partition, receipt, families, metadata):
    if (not isinstance(receipt, dict) or any(receipt.get(k) != v for k, v in metadata.items())
            or receipt.get("automatic_stage3") is not False):
        raise ValueError("wrong " + reg["protocol_version"] + " " + partition + " receipt binding")
    try:
        limits = (_compact_limits_v43(reg, partition, families)
                  if reg["protocol_version"] in _FROZEN_PROTOCOLS else {})
        digest, score_fields = _verified_panel(reg["selection_public_key"], partition, tuple(_roster(reg, partition)),
                                               encode_msg(families), encode_msg(receipt), encode_msg(limits))
        if set(receipt) != set(metadata) | score_fields | {
                "episodes", "attempt_inventory", "attempt_inventory_digest", "signature"}:
            raise ValueError("unexpected v4 receipt fields")
        return digest
    except _ERRORS as exc:
        raise ValueError("invalid signed " + reg["protocol_version"] + " " + partition + " evidence: " + str(exc)) from exc


def _dev_metadata(reg, panel, source, families):
    data = dict(schema=_receipt_schema(panel, reg["protocol_version"]), automatic_stage3=False, partition=panel,
                manifest_sha256=source, root_families=families, **_execution(reg))
    if panel == "dev_stress":
        if source != _STRESS_PIN["sha256"] or canonical_digest(families) != _STRESS_PIN["root_families_digest"]:
            raise ValueError("wrong DEV-Stress manifest or assignment map")
        data["dev_stress_manifest_pin"] = dict(_STRESS_PIN)
    return data


def evaluate_dev_qualification_v4(panel, manifest, episodes, *, active_seals, executable_commit,
                                  runtime_dependency_digest, native_backend_seal, selection_public_key, signing_key,
                                  follower_cohort, attempt_manifest=None, protocol_version=OVERLAY_PROTOCOL_V4_2_VERSION):
    """Issue the five-arm qualification evidence later replayed at registration and preflight."""
    spec, _ = _protocol(protocol_version)
    _matched_roster(spec, active_seals)
    if panel not in _DEV:
        raise ValueError("unknown DEV panel")
    doc = screen.read_document(manifest)
    if panel == "dev_stress":
        if screen._scripts().matrix.dev_stress_manifest_pin(doc) != _STRESS_PIN:
            raise ValueError("wrong DEV-Stress manifest or assignment map")
    else:
        (dev_manifest_v2 if panel == "discover" else critical)._verify(doc)
    roots = _roots(doc, panel)
    if len(roots) != _DEV[panel][0]:
        raise ValueError("incomplete DEV root panel")
    backend = dict(native_backend_seal)
    backend.setdefault("shared_object_sha256", backend.get("compiled_binary_sha256"))
    reg = dict(active_seals=active_seals, selection_public_key=selection_public_key, executable_commit=executable_commit,
               native_backend_seal=backend, runtime_dependency_digest=runtime_dependency_digest,
               follower_cohort=follower_cohort, protocol_version=protocol_version)
    _check_runtime(reg)
    ledger, _, history = _collect(reg, panel, roots, episodes, attempt_manifest=attempt_manifest)
    if spec is not _SPEC:
        reg["tree_artifacts"] = _tree_artifacts(next(iter(ledger.values()))["arms"][_P])
    receipt = dict(_dev_metadata(reg, panel, doc["sha256"], _families(roots)), **history,
                   **_score(ledger, panel, expected_roots=roots, protocol_version=protocol_version),
                   episodes=_serialize(ledger))
    _sign_receipt(reg, receipt, signing_key)
    return receipt


def build_v43_to_v44_decision_change_ledger(historical, amended):
    """Pair the two interpretations of exactly the same observed episodes."""
    before, after = historical["episodes"], amended["episodes"]
    if before.keys() != after.keys():
        raise ValueError("unmatched archived episode sets")
    old_illegal, new_illegal = (set(r["illegal_episodes"]) for r in (historical, amended))
    extras = []
    for report in (historical, amended):
        by_episode = defaultdict(list)
        for atom in report["extra_native_harm_atoms"]:
            by_episode[atom["episode_id"]].append(atom)
        extras.append(by_episode)
    changes = {}
    for key in sorted(before):
        old, new = before[key], after[key]
        if (old["family_uid"] != new["family_uid"] or old["regime"] != new["regime"]
                or old["arms"].keys() != new["arms"].keys() or old["edges"].keys() != new["edges"].keys()
                or any(old["arms"][n]["attempt_uid"] != new["arms"][n]["attempt_uid"] for n in old["arms"])):
            raise ValueError("unmatched archived episode identity")
        comparisons = {}
        for label in old["edges"]:
            pair = []
            for cell in (old, new):
                edge = cell["edges"][label]
                edge = edge if isinstance(edge, Mapping) else edge.to_dict()
                pair.append({k: edge[k] for k in ("classification", "rescue_credit_allowed",
                                                 "retention_credit_allowed", "exposure_verified")})
            if pair[0] != pair[1]:
                comparisons[label] = dict(v43=pair[0], v44=pair[1])
        changes[key] = dict(family_uid=new["family_uid"], edge_changes=comparisons,
                            illegal_v43=key in old_illegal, illegal_v44=key in new_illegal,
                            extra_native_harm_v43=extras[0][key], extra_native_harm_v44=extras[1][key],
                            identity_verified=new["emergency_candidate_identity_witness"]["verified"],
                            joint_harm_containment=new["joint_harm_containment"])
    fields = ("status", "failed_gates", "inherited_harm_containment", "net_verified_E", "net_verified_ER",
              "LostT1", "Pass_50", "Pass_55", "c_n", "c_r")
    return dict(v43={k: historical[k] for k in fields}, v44={k: amended[k] for k in fields}, episodes=changes)


def _official_v43_attempt_history_status(inventory, expected_cells, *, follower_cohort=None):
    """Replay the original DEV inventory including all retained failures and startup discards."""
    # An interrupted tree worker may have no seal. Recover its registered name
    # only through the producer's explicit previous-attempt links.
    inventory = [dict(item) for item in inventory]
    by_uid = {item["attempt_uid"]: item for item in inventory}
    for item in inventory:
        if item["status"] != "PASS":
            continue
        previous = by_uid.get(item["previous_attempt_uid"])
        while previous and previous["arm"] == screen.TREE and item["arm"] != screen.TREE:
            previous["arm"] = item["arm"]
            previous = by_uid.get(previous["previous_attempt_uid"])
    try:
        screen.validate_attempt_inventory_v4(
            sorted(inventory, key=lambda item: item["attempt_uid"]), expected_cells,
            follower_cohort=follower_cohort, protocol_version=OVERLAY_PROTOCOL_V4_3_VERSION)
    except ValueError as exc:
        return "REJECTED_INVALID_ATTEMPT_HISTORY_V4: " + str(exc)
    return "VALID_ATTEMPT_HISTORY_V4"


def diagnose_archived_dev_v44(panel, manifest, archived_rows, *, source_acquisition_commit, source_protocol,
                              analysis_commit, source_attempt_manifest_digest, active_seals,
                              source_attempt_manifest=None, controller_runtime_digest=None,
                              native_backend_seal=None, follower_cohort=None):
    """Read old DEV tapes without relabeling them or asserting prospective acquisition.

    The optional source manifest is the sequence of original per-shard producer
    records. Without it the digest is disclosed as a supplied provenance pin only.
    """
    if panel not in _DEV or source_protocol != OVERLAY_PROTOCOL_V4_3_VERSION:
        raise ValueError("expected archived v4/3 DEV data")
    if any(not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{7,40}", commit)
           for commit in (source_acquisition_commit, analysis_commit)):
        raise ValueError("expected source acquisition and analysis git revisions")
    _digest(source_attempt_manifest_digest)
    matrix = screen._scripts().matrix
    producer = None
    if source_attempt_manifest is not None:
        if canonical_digest(source_attempt_manifest) != source_attempt_manifest_digest:
            raise ValueError("mismatched archived attempt manifest")
        producer = matrix._AttemptManifestV4(source_attempt_manifest)
    doc = screen.read_document(manifest)
    if panel == "dev_stress":
        if matrix.dev_stress_manifest_pin(doc) != _STRESS_PIN:
            raise ValueError("mismatched archived DEV-Stress assignment")
    else:
        (dev_manifest_v2 if panel == "discover" else critical)._verify(doc)
    roots = _roots(doc, panel)
    roster = _matched_roster(_SPEC_3, active_seals)
    pairs = _pairs(panel, _CANDIDATE_44)
    expected = _expected(roots, panel, roster)
    historical, amended, pending = {}, {}, {}
    retained, seen, inventory = [], set(), []
    sources = screen.source_hashes_at(screen.PROJECT, source_acquisition_commit)
    reg = None
    for item in _raw_rows(archived_rows):
        if isinstance(item, Mapping):
            row, name = item, item["arm"]
            if row["status"] == "PASS" and name == screen.TREE:
                seal = matrix._recorded_seal(name, row["run"], row["seal"]).digest()
                name = next((n for n in roster if active_seals[n] == seal), None)
        else:
            name, row = item
        uid, regime, attempt = row["root_id"], row["regime"], row["attempt_uid"]
        if not attempt or attempt in seen:
            raise ValueError("duplicate or missing archived attempt UID")
        seen.add(attempt)
        digest = make_packet_digest(row)
        if producer is not None:
            producer.verify(row, digest)
        run = row.get("run") or {}
        record = screen._attempt_inventory_item_v4(name, row, run, digest)
        record["discarded_retry_attempts"] = [
            retry["attempt_uid"] for source in (row, run) for retry in source.get("discarded_retry_attempts", ())]
        if row["status"] == "PASS" and record["scene_contacts"]:
            record["rear_first_scene_contact_frame"] = matrix._first_rear_scene_contact(run)
        inventory.append(record)
        if row["status"] != "PASS":
            retained.append(dict(attempt_uid=attempt, status=row["status"], row_digest=digest))
            continue
        if (uid, regime, name) not in expected:
            raise ValueError("unexpected or duplicate archived PASS")
        expected.remove((uid, regime, name))
        plan, run = row["seal"], row["run"]
        if not plan["code_commit"].startswith(source_acquisition_commit) or plan["sources"] != sources:
            raise ValueError("archived policy sources disagree with acquisition commit")
        if reg is None:
            reg = dict(protocol_version=source_protocol, executable_commit=plan["code_commit"],
                       active_seals=active_seals, native_backend_seal=native_backend_seal or run["native_backend"],
                       follower_cohort=follower_cohort or run["follower_cohort"])
        root = roots[str(uid)]
        key = f"{uid}/{regime}/exogenous"
        group, legalities = pending.setdefault(key, ({}, {}))
        # Reuse this row's /3 projections while still checking the /4 snapshot
        # clocks, actors and lane excess. Retain only the resulting measurements.
        projections = []
        obs, arm, _ = _arm_evidence(matrix, reg, name, row, root, regime, archived_projections=projections)
        poses = matrix._applied_poses_v44(row, projections=projections)
        legalities[name] = matrix._contact_aware_legality_v44(row, obs.profile, poses=poses)
        arm["trajectory_digest"] = digest
        group[name] = row, obs, arm
        if len(group) != len(roster):
            continue
        historical[key] = _matched_cell_v4(group, root["family_uid"], regime, roster, pairs, _SPEC_3)
        reconstructed = {}
        for n, (raw, observation, endpoint) in group.items():
            legality = legalities[n]
            if legality["contact_legality_class"] == "INVALID_CHRONOLOGY":
                raise ValueError("missing archived legality chronology")
            facts = dict(legality, task_terminal_tick=endpoint["ticks"], evidence_terminal_tick=endpoint["ticks"])
            coverage = dict(archived_scene_sensor_coverage=["rear"], diagnostic_only=True)
            tape = dict(raw, metrics=dict(raw["metrics"], **facts),
                        run=dict(raw["run"], protocol_version=source_protocol, **coverage))
            trace = screen._physical_trace_v44(tape, observation, archived_diagnostic=True)
            reconstructed[n] = tape, trace, dict(
                endpoint, **facts, **coverage, **trace.compact_evidence(endpoint["observation_start_frame"]))
        amended[key] = _matched_cell_v4(reconstructed, root["family_uid"], regime, roster, pairs, _SPEC_4,
                                        archived=True)
        del pending[key]
    if producer is not None:
        producer.finish()
    if expected or pending or reg is None or len(roots) != _DEV[panel][0]:
        raise ValueError("incomplete archived DEV panel")
    loop = "scripts/hegel_contingency/run_v4_online_hegel_loop.py"
    loop_source = screen._git(screen.PROJECT, "show", reg["executable_commit"] + ":./" + loop)
    runtime_digest = make_packet_digest(dict(sources={**sources, loop: sha256(loop_source).hexdigest()},
                                             native_backend=_worker_backend(reg)))
    if controller_runtime_digest is not None and controller_runtime_digest != runtime_digest:
        raise ValueError("archived controller runtime digest mismatch")
    official = _official_v43_attempt_history_status(
        inventory, _expected(roots, panel, roster), follower_cohort=reg["follower_cohort"])
    old = _score(historical, panel, expected_roots=roots, protocol_version=source_protocol)
    new = _score(amended, panel, expected_roots=roots, protocol_version=OVERLAY_PROTOCOL_V4_4_VERSION, archived=True)
    old["episodes"], new["episodes"] = _serialize(historical), _serialize(amended)
    censoring = {k: {n: a["censoring"] for n, a in cell["arms"].items()} for k, cell in amended.items()}
    return dict(diagnostic_only=True, registration_ready=False, partition=panel, manifest_sha256=doc["sha256"],
                archived_scene_sensor_coverage=["rear"], official_v43_attempt_history_status=official,
                provisional_pass_only_v43_status=old["status"], diagnostic_v44_status=new["status"],
                source_acquisition_commit=source_acquisition_commit, source_protocol=source_protocol,
                source_protocol_digest=OVERLAY_PROTOCOL_V4_3_DIGEST, source_policy_seals=dict(active_seals),
                source_attempt_manifest=source_attempt_manifest_digest, source_manifest_verified=producer is not None,
                retained_non_pass_attempts=retained, controller_runtime_digest=runtime_digest,
                analysis_commit=analysis_commit, analysis_protocol=OVERLAY_PROTOCOL_V4_4_VERSION,
                analysis_protocol_digest=OVERLAY_PROTOCOL_V4_4_DIGEST, censoring_inventory=censoring,
                decision_change_ledger=build_v43_to_v44_decision_change_ledger(old, new), **new)


def _dev_bindings(reg):
    receipts = reg["dev_qualification_receipts"]
    if not isinstance(receipts, dict) or receipts.keys() != _DEV.keys():
        raise ValueError("all three DEV qualification receipts required")
    digests, inventories = {}, {}
    for panel, receipt in receipts.items():
        if not isinstance(receipt, dict):
            raise ValueError("expected a signed DEV qualification receipt")
        source = receipt.get("manifest_sha256")
        _digest(source)
        families = receipt.get("root_families")
        if (not isinstance(families, dict) or len(families) != _DEV[panel][0]
                or any(type(uid) is not str or not re.fullmatch("0|[1-9][0-9]*", uid)
                       or type(f) is not str or not f.strip() for uid, f in families.items())
                or set(Counter(families.values()).values()) != {4}
                or panel in _DEV_SOURCES and (families != reg["root_families"][panel]
                                              or source != _source_pin(reg, _DEV_SOURCES[panel]))
                or panel == "dev_stress" and not set(families.values()).issubset(
                    reg["root_families"]["dev_criticality"].values())):
            raise ValueError("wrong DEV qualification panel")
        # A five-arm qualification may precede a descriptive V4.2 comparison
        # at selection. Whenever DEV includes it, bind its exact seal too.
        panel_reg = reg
        if (reg["protocol_version"] in _FROZEN_PROTOCOLS and "V4.2" in reg["active_seals"]
                and isinstance(receipt.get("policy_seals"), dict) and "V4.2" not in receipt["policy_seals"]):
            panel_reg = dict(reg, active_seals={n: reg["active_seals"][n] for n in ROSTER_V4_3})
        metadata = _dev_metadata(panel_reg, panel, source, families)
        digests[panel] = _verify_panel(panel_reg, panel, receipt, families, metadata)
        if (panel_reg is not reg
                and _frozen_role_seal("V4.2", receipt["tree_workers"][_P]) != reg["active_seals"]["V4.2"]):
            raise ValueError("unregistered v4/3 matched V4.2 settings")
        inventories[panel] = receipt["attempt_inventory_digest"]
    return dict(dev_qualification_receipt_digests=digests, dev_attempt_inventory_digest=canonical_digest(inventories))


def _receipt_schema(partition, version):
    prefix = "dev-qualification" if partition in _DEV else _RECEIPTS[partition]
    return prefix + "-" + version.split("-")[-1]


def _metadata(reg, partition, ancestry):
    names = _roster(reg, partition)
    version = reg["protocol_version"]
    identity = (dict(protocol_version=version, candidate=reg["candidate"], parent=reg["parent"])
                if version in _FROZEN_PROTOCOLS else {})
    if version in _FROZEN_PROTOCOLS:
        identity["tree_artifacts"] = _tree_artifacts(reg)
        if partition == _CERT:
            identity["cert_assignment_map_digest"] = reg["cert_assignment_map_digest"]
    return dict(schema=_receipt_schema(partition, version), partition=partition, **identity,
                stage=reg["stage"] if partition == _SELECT else partition, automatic_stage3=False,
                follower_cohort=reg["follower_cohort"],
                registration_digest=canonical_digest(reg), protocol_digest=reg["protocol_digest"],
                manifest_sha256=_source_pin(reg, partition), adjudicator_version=reg["adjudicator_version"],
                policy_seals={n: reg["active_seals"][n] for n in names},
                stage_manifest_digest=(reg["stage_manifest_digest"] if partition == _SELECT else
                                       canonical_digest(reg["root_families"][partition])),
                git_shas=dict.fromkeys(names, reg["executable_commit"]), **ancestry)


def _chain(reg, partition, selection_lock, expected_lock_digest, replication_report, confirmation_report):
    if partition not in _STAGES:
        raise ValueError("unknown v4/2 stage")
    reports = (selection_lock, replication_report, confirmation_report)
    if partition != _SELECT:
        if expected_lock_digest is None:
            raise ValueError("missing independent selection lock SHA-256 pin")
        _digest(expected_lock_digest)
    elif expected_lock_digest is not None:
        raise ValueError("unexpected selection lock pin")
    ancestry = {}
    for previous, supplied in zip(_STAGES, reports):
        required = _STAGES.index(previous) < _STAGES.index(partition)
        if required != (supplied is not None):
            raise ValueError("missing or unexpected " + _RECEIPTS[previous])
        if required:
            field = _RECEIPTS[previous] + "_digest"
            document = screen.read_document(supplied)
            if not isinstance(document, Mapping):
                raise ValueError("invalid signed " + _RECEIPTS[previous])
            receipt = dict(document)
            digest = receipt.pop(field, None)
            metadata = dict(_metadata(reg, previous, ancestry), winner_name=reg.get("candidate", _V))
            actual = _verify_panel(reg, previous, receipt, reg["root_families"][previous], metadata)
            if digest != actual or previous == _SELECT and digest != expected_lock_digest:
                raise ValueError("wrong v4/2 " + field)
            ancestry[field] = digest
    return ancestry


def preflight_overlay_v4(partition, *, registration, selection_lock=None, expected_lock_digest=None,
                         replication_report=None, confirmation_report=None, manifest=None,
                         official_xmls=None, xodr_by_town=None, expected_excluded_digests=None, follower_cohort=None):
    """Verify DEV and every required ancestor before allowing access to the next cohort."""
    reg = validate_overlay_registration_v4(registration)
    if follower_cohort is not None and follower_cohort != reg["follower_cohort"]:
        raise ValueError("mismatched registered v4/2 follower cohort")
    _check_runtime(reg)
    _chain(reg, partition, selection_lock, expected_lock_digest, replication_report, confirmation_report)
    if manifest is not None:
        _stage_roots(reg, partition, screen.read_document(manifest), official_xmls=official_xmls,
                     xodr_by_town=xodr_by_town, expected_excluded_digests=expected_excluded_digests)
    elif any(p is not None for p in (official_xmls, xodr_by_town, expected_excluded_digests)):
        raise ValueError("missing v4/2 manifest for external replay")
    return reg


def _certificate_statistics(reg, doc, roots, ledger, seal, score):
    """Compare the paired estimates to the independently computed matrix score."""
    from .cert_cohort_adapter import build_cert_expected_assignment_map

    candidate = reg.get("candidate", _V)
    episodes, direct = certification._matrix_pairs_v4(ledger, candidate, seal.digest(), roots)
    stats = certification.compute_incremental_overlay_statistics_v4(
        seal, episodes, direct_edges=direct,
        ledger_v44=ledger if reg["protocol_version"] == OVERLAY_PROTOCOL_V4_4_VERSION else None,
        expected_assignment_map=build_cert_expected_assignment_map(doc),
        delta_by_regime=dict.fromkeys(certification.REGIMES, .05),
        **certification.JOINT_95_CERT_ALLOCATION)
    if (stats["policy_digest"] != reg["candidate_policy_seal"] or seal.code_commit != reg["executable_commit"]
            or stats["assignment_map_digest"] != reg["cert_assignment_map_digest"]):
        raise ValueError("final candidate or assignment differs from the registered certification cohort")
    e = stats["regime_reports"]["E"]
    net = len(e.newly_protected) - len(e.newly_lost)
    retention = stats["retention_report"]
    if net < _SPEC["certification_min_net_E"]:
        stats["failed_gates"] += ("certification_min_net_E",)
    if not retention.pooled_denominator or not retention.incremental_B_pass:
        stats["failed_gates"] += ("option_b",)
    if net != score["net_verified_E"] or retention.to_dict() != score["retention_report"]:
        stats["failed_gates"] += ("inconsistent_matrix_statistics",)
    if stats["failed_gates"]:
        score["failed_gates"].append("joint_95")
        if score["status"] != _INVALID:
            score["status"] = _STOP
    score.update(cert_allocation="joint_95", W_net=net)
    return stats


def _adjudicate(reg, partition, manifest, episodes, *, attempt_manifest=None, selection_lock=None,
                expected_lock_digest=None, replication_report=None, confirmation_report=None, **geometry):
    ancestry = _chain(reg, partition, selection_lock, expected_lock_digest, replication_report, confirmation_report)
    info = _metadata(reg, partition, ancestry)
    candidate = reg.get("candidate", _V)
    version = reg["protocol_version"]
    try:
        doc = screen.read_document(manifest)
        roots = _stage_roots(reg, partition, doc, **geometry)
        ledger, seals, history = _collect(reg, partition, roots, episodes, attempt_manifest=attempt_manifest)
        info.update(history)
        result = _score(ledger, partition, protocol_version=version)
        if partition == _CERT:
            # Recheck the registration after consuming the caller's attempt stream.
            if canonical_digest(reg) != info["registration_digest"]:
                raise ValueError("registration changed while collecting the final matrix")
            # Even the nested verdict must reject a panel whose relative
            # statistics pass while absolute safety or completeness fails.
            stats = _certificate_statistics(reg, doc, roots, ledger, seals[candidate], result)
            failed = (*stats["failed_gates"], *result["failed_gates"])
            if result["invalid_evidence"]:
                failed += ("invalid_final_panel",)
            stats["failed_gates"] = tuple(dict.fromkeys(failed))
            certificate = certification.IncrementalOverlayCertificationVerdictV4(
                approved=result["status"] == _PASSED[_CERT] and not failed,
                protocol_digest=reg["protocol_digest"], **stats)
            result["incremental_certification"] = certificate.to_dict()
    except _ERRORS as exc:
        if isinstance(exc, screen.InvalidAttemptHistoryV4):
            info.update(attempt_inventory=exc.attempt_inventory, attempt_inventory_digest=exc.attempt_inventory_digest)
        if version in _FROZEN_PROTOCOLS:
            # Missing evidence supplies no denominator. Never score the available subset.
            info.update(_burden_thresholds(), c_n=None, c_r=None, c_n_full_horizon=None, c_r_full_horizon=None)
            if partition == _CERT:
                info["historical_all_arm_completion_sensitivity"] = []
        return dict(info, status=_INVALID, winner_name=None, invalid_evidence=[str(exc)], failed_gates=[],
                    **(_family_rescues({}, candidate) if partition == _SELECT else {}))
    return dict(info, **result, episodes=_serialize(ledger),
                winner_name=candidate if result["status"] == _passed(partition, version) else None)


def adjudicate_stage1_v4(registration, selection_manifest, episodes, *, attempt_manifest=None):
    return _adjudicate(validate_overlay_registration_v4(registration), _SELECT, selection_manifest, episodes,
                       attempt_manifest=attempt_manifest)


def evaluate_overlay_stage_v4(partition, manifest, episodes, *, registration, signing_key, selection_lock=None,
                              expected_lock_digest=None, replication_report=None, confirmation_report=None,
                              official_xmls=None, xodr_by_town=None, expected_excluded_digests=None, attempt_manifest=None):
    """Sign passes and stops. Only a verified pass can authorize the next stage."""
    reg = validate_overlay_registration_v4(registration)
    _check_runtime(reg)
    report = _adjudicate(reg, partition, manifest, episodes, attempt_manifest=attempt_manifest,
                         selection_lock=selection_lock, expected_lock_digest=expected_lock_digest,
                         replication_report=replication_report, confirmation_report=confirmation_report,
                         official_xmls=official_xmls,
                         xodr_by_town=xodr_by_town, expected_excluded_digests=expected_excluded_digests)
    _sign_receipt(reg, report, signing_key)
    report[_RECEIPTS[partition] + "_digest"] = canonical_digest(report)
    return report


def evaluate_overlay_selection_v4(registration, selection_manifest, episodes, *, signing_key, attempt_manifest=None):
    return evaluate_overlay_stage_v4(_SELECT, selection_manifest, episodes, registration=registration,
                                     signing_key=signing_key, attempt_manifest=attempt_manifest)


def validate_overlay_stage_report_v4(partition, report, registration, *, manifest, episodes, selection_lock=None,
                                     expected_lock_digest=None, replication_report=None, confirmation_report=None,
                                     attempt_manifest=None):
    """Verify the signature and replay original evidence independent of all supplied scores."""
    reg = validate_overlay_registration_v4(registration)
    row = dict(screen.read_document(report))
    field = _RECEIPTS[partition] + "_digest"
    digest = row.pop(field, None)
    if (canonical_digest(row) != digest
            or partition == _SELECT and expected_lock_digest is not None and digest != expected_lock_digest):
        raise ValueError("stage report digest mismatch")
    _verify_signature(reg, row)
    row.pop("signature")
    expected = _adjudicate(reg, partition, manifest, episodes, attempt_manifest=attempt_manifest,
                           selection_lock=selection_lock,
                           expected_lock_digest=None if partition == _SELECT else expected_lock_digest,
                           replication_report=replication_report, confirmation_report=confirmation_report)
    if canonical_digest(expected) != canonical_digest(row):
        raise ValueError("v4 replay disagrees with signed adjudication")
    row[field] = digest
    return row


def validate_selection_report_v4(report, registration, *, selection_manifest, episodes, expected_lock_digest=None,
                                 attempt_manifest=None):
    return validate_overlay_stage_report_v4(_SELECT, report, registration, manifest=selection_manifest,
                                            episodes=episodes, expected_lock_digest=expected_lock_digest,
                                            attempt_manifest=attempt_manifest)


def validate_selection_lock_v4(selection_lock, registration, *, selection_manifest, episodes, expected_lock_digest,
                               attempt_manifest=None):
    _digest(expected_lock_digest)
    result = validate_selection_report_v4(selection_lock, registration, selection_manifest=selection_manifest,
                                          episodes=episodes, expected_lock_digest=expected_lock_digest,
                                          attempt_manifest=attempt_manifest)
    if result["status"] != _passed(_SELECT, result.get("protocol_version", OVERLAY_PROTOCOL_V4_2_VERSION)):
        raise ValueError("failed selection cannot authorize a v4 lock")
    return result
