"""Prospective successor overlay. Recompute every decision at each trust boundary.

Only registration and a separately pinned, signed Selection lock are roots of
trust. Reports carry direct, clocked episode evidence, not trusted pass bits.
The historical panel reader and statistical primitives remain version-neutral
inputs to this independent protocol.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache, wraps
from math import ceil, isfinite

from . import dev_criticality_v1 as critical
from .canonical import canonical_digest
from .certification import (
    JOINT_95_CERT_ALLOCATION, REGIMES, assignment_map_digest, certify_incremental_overlay_policy,
)
from .contact_adjudication import ContactProfile
from .contracts import _digest
from .ipc_protocol import decode_msg, encode_msg, make_packet_digest
from ._ed25519_v3 import ed25519_sign, ed25519_valid_public_key, ed25519_verify
from .native_attestation_v3 import compute_runtime_dependency_digest_v3
from .receipts import EpisodeCouplingOutcome
from .tree_promotion import (
    OVERLAY_PROTOCOL_V3_DIGEST, OVERLAY_PROTOCOL_V3_SPEC, DevEpisodeOutcome,
    _consistent_endpoints, _eligible_rescue, qualify_standalone_overlay,
)

_SELECTION, _REPLICATION, _CONFIRMATION, _CERT = OVERLAY_PROTOCOL_V3_SPEC["ordered_stages"]
_LAYOUT = OVERLAY_PROTOCOL_V3_SPEC["families_roots_cells"]
_FAMILY_COUNTS = {"discover": 12, "dev_criticality": 24, "exhausted_selection_16": 4,
                  **{stage: size[0] for stage, size in _LAYOUT.items()}}
_SOURCE = {"discover": "dev_manifest_v2", "exhausted_selection_16": "dev_manifest_v2",
           _CONFIRMATION: "dev_manifest_v2", "dev_criticality": "dev_criticality_v1",
           _REPLICATION: "dev_criticality_v1", _CERT: "cert_cohort_n120_v1"}
_ROSTER = OVERLAY_PROTOCOL_V3_SPEC["selection"]["roster"]
_PARENT, _SUCCESSOR = _ROSTER[-2:]
_TREE = "HEGEL_TREE"
_PASSED = {_SELECTION: "PASSED_SELECTION_V3", _REPLICATION: "PASSED_OVERLAY_REPLICATION_V3",
           _CONFIRMATION: "PASSED_OVERLAY_CONFIRMATION_V3", _CERT: "PASSED_OVERLAY_CERTIFICATION_V3"}
_RECEIPTS = {_SELECTION: "selection_lock", _REPLICATION: "replication_report",
             _CONFIRMATION: "confirmation_report", _CERT: "certificate"}
# _rollout uses the same 20 Hz clock and 3.5 s history for every v3 root.
# Its 87-tick completion floor covers even the slowest 56 m crossing (13 m/s).
_HISTORY_TICKS = ceil(critical.PREHISTORY_S / .05 - 1e-9)
_MIN_SAFE_TICKS = _HISTORY_TICKS + 87
_MAX_TICKS = _HISTORY_TICKS + round(12. / .05)
_CLOCKS = ("n_ticks", "observation_start_frame", "first_decision_frame", "last_applied_frame")


def _checked(function):
    """Malformed JSON and malformed typed evidence have the same rejection API."""
    @wraps(function)
    def validate(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError("incomplete v3 evidence for " + function.__name__) from exc
    return validate


def _read(document):
    from .overlay_screen import read_document
    row = read_document(document)
    if not isinstance(row, dict):
        raise ValueError("expected v3 document")
    return row


def _assignments(manifest, stage):
    """Project immutable scenario IDs without renumbering a shared container."""
    partition = "selection" if stage == "exhausted_selection_16" else stage
    roots = {}
    for s in manifest["scenarios"]:
        if s["partition"] != partition:
            continue
        uid = s["root_id"]
        if type(uid) is not int or uid < 0 or str(uid) in roots:
            raise ValueError("invalid or duplicate root")
        roots[str(uid)] = {k: s[k] for k in ("family_uid", "corridor_uid", "mechanism",
                                             "criticality_stratum", "criticality_profile") if k in s}
    return roots


def compute_stage_manifest_digest_v3(source_sha256, stage, assignment_digest, excluded_root_ids=()):
    """Domain-separate a stage projection from the immutable source container."""
    _digest(source_sha256)
    _digest(assignment_digest)
    excluded = sorted(excluded_root_ids)
    if (stage not in _FAMILY_COUNTS or len(set(excluded)) != len(excluded)
            or any(type(i) is not int or i < 0 for i in excluded)):
        raise ValueError("invalid stage or root exclusion")
    return canonical_digest(dict(schema="stage-manifest-v3/1", source_sha256=source_sha256,
                                 stage=stage, assignment_digest=assignment_digest, excluded_root_ids=excluded))


def _validate_roots(roots, stage, evidence):
    from .cert_cohort_adapter import validate_cert_profile
    families = _FAMILY_COUNTS[stage]
    assignments = evidence["stage_families"][stage]
    if (len(roots) != families * 4 or len(assignments) != families
            or canonical_digest(roots) != evidence["assignment_digests"][stage]):
        raise ValueError("stage root assignment mismatch")
    mechanisms, strata = defaultdict(list), {}
    for uid, row in roots.items():
        family = row["family_uid"]
        if (not uid.isdecimal() or assignments.get(family) != row["corridor_uid"]
                or row["mechanism"] not in critical.MECHANISMS):
            raise ValueError("unregistered physical assignment")
        mechanisms[family].append(row["mechanism"])
        if stage in ("dev_criticality", _SELECTION, _REPLICATION, _CERT):
            profile, stratum = row["criticality_profile"], row["criticality_stratum"]
            (validate_cert_profile if stage == _CERT else critical.validate_criticality_profile)(profile, stratum)
            if strata.setdefault(family, stratum) != stratum:
                raise ValueError("mixed stratum within family")
    if (mechanisms.keys() != assignments.keys()
            or any(len(m) != 4 or set(m) != set(critical.MECHANISMS) for m in mechanisms.values())
            or strata and Counter(strata.values()) != dict.fromkeys(critical.STRATA, families // 3)):
        raise ValueError("incomplete v3 family, mechanism or stratum coverage")


@lru_cache(maxsize=2)
def _project_sources(selection_json):
    """Rebuild the proof from the exact source bytes, never a caller's digest.

    Cache only by the entire immutable JSON string. No caller receives the
    cached mappings by reference. A single changed byte requires a new replay.
    """
    from .overlay_screen import FROZEN_CRITICALITY_EXCLUSIONS
    from .selection_v3 import certification_projection_v3, verify_fresh_selection_v3_manifest
    selection = verify_fresh_selection_v3_manifest(decode_msg(selection_json))
    sources = selection["exclusion_sources"]
    cert_source = sources[_SOURCE[_CERT]]
    # A loaded projection can prove the slots, but cannot prove the formatting
    # of the original file. File-level pins require the preserved UTF-8 bytes.
    if "file_sha256" in cert_source:
        raise ValueError("certification file pin requires original source bytes")
    cert = certification_projection_v3(cert_source)
    excluded = selection["exclusion_proof"]
    pins = excluded["excluded_manifest_digests"]
    if (sources["dev_criticality_v1"]["excluded_manifest_sha256"] != pins["dev_manifest_v2"]
            or cert["excluded_dev_v2_sha256"] != pins["dev_manifest_v2"]
            or cert["excluded_dev_crit_v1_sha256"] != pins["dev_criticality_v1"]
            or cert["sha256"] != pins[_SOURCE[_CERT]]):
        raise ValueError("inconsistent source manifest identities")
    documents = {k: sources[v] for k, v in _SOURCE.items()}
    documents.update({_SELECTION: selection, _CERT: cert})
    source_pins = {k: doc["sha256"] for k, doc in documents.items()}
    if len({source_pins[k] for k in _LAYOUT}) != 4:
        raise ValueError("expected four distinct active source containers")
    proof = dict(schema="cross-manifest-exclusion-v3/1", source_manifest_digests=source_pins,
                 excluded_manifest_digests=pins, exclusion_proof_digest=canonical_digest(excluded),
                 stage_families={}, stage_specific_manifest_digests={}, assignment_digests={},
                 qualification_families={}, cert_canonical_sha256=cert["canonical_sha256"],
                 sampling_frame_digest=cert["sampling_frame_digest"],
                 cert_projection_digest=make_packet_digest(cert))
    for name in ("partition_counts", "cert_primary_corridor_uids", "cert_reserve_corridor_uids",
                 "borrowed_cert_reserves"):
        proof[name] = excluded[name]
    seen, used = set(), set()
    for stage, document in documents.items():
        roots = _assignments(document, stage)
        families = {r["family_uid"]: r["corridor_uid"] for r in roots.values()}
        ids = set(families.values())
        if (len(ids) != _FAMILY_COUNTS[stage] or seen.intersection(families) or used.intersection(ids)
                or any(not k.strip() or not v.strip() for k, v in families.items())):
            raise ValueError("overlapping or missing " + stage + " families")
        seen.update(families)
        used.update(ids)
        if stage == _CERT and (ids != set(proof["cert_primary_corridor_uids"])
                              or ids.intersection(proof["cert_reserve_corridor_uids"])):
            raise ValueError("certification reserve substitution")
        proof["stage_families"][stage] = families
        assignment = proof["assignment_digests"][stage] = canonical_digest(roots)
        _validate_roots(roots, stage, proof)
        omitted = FROZEN_CRITICALITY_EXCLUSIONS if stage == "dev_criticality" else ()
        proof["stage_specific_manifest_digests"][stage] = compute_stage_manifest_digest_v3(
            source_pins[stage], stage, assignment, omitted)
        if stage in ("discover", "dev_criticality"):
            eligible = {r["family_uid"] for uid, r in roots.items() if int(uid) not in omitted}
            if len(eligible) != (12 if stage == "discover" else 21):
                raise ValueError("inconsistent DEV root exclusions")
            proof["qualification_families"][stage] = sorted(eligible)
    return proof


@_checked
def build_cross_manifest_exclusion_evidence_v3(selection_manifest, *, stage_specific_manifest_digests=None,
                                                stage_families=None, assignment_digests=None,
                                                source_manifest_digests=None):
    """Derive all seven projections from Fresh Selection and its verified source documents."""
    document = encode_msg(_read(selection_manifest))
    proof = deepcopy(_project_sources(document))
    for name, supplied in (("stage_specific_manifest_digests", stage_specific_manifest_digests),
                           ("stage_families", stage_families), ("assignment_digests", assignment_digests),
                           ("source_manifest_digests", source_manifest_digests)):
        if supplied is not None and supplied != proof[name]:
            raise ValueError("inconsistent " + name)
    return dict(proof, selection_manifest_json=document)


def _check_exclusion(proof, pins, sources):
    # Replaying Fresh Selection checks the physical separation of all 131
    # certification slots against each other and the other 67 source rows.
    derived = _project_sources(proof["selection_manifest_json"])
    supplied = {k: v for k, v in proof.items() if k != "selection_manifest_json"}
    if (canonical_digest(supplied) != canonical_digest(derived)
            or derived["stage_specific_manifest_digests"] != pins
            or derived["source_manifest_digests"] != sources):
        raise ValueError("inconsistent cross-manifest exclusion proof or stage pins")


def _check_runnable(root):
    from .overlay_screen import _scripts
    from .selection_v3 import validate_launch_geometry_v3

    def finite(x):
        return type(x) in (float, int) and isfinite(x)

    extension = root["upstream_extension"]
    if (not root["town"].strip() or type(root["sign"]) is not int or root["sign"] not in (-1, 1)
            or any(not finite(root[k]) or root[k] * root["sign"] <= 0 for k in ("adjacent_m", "emergence_m"))
            or len(root["route"]) < 26 or not extension["route"] or root["prehistory_s"] != critical.PREHISTORY_S):
        raise ValueError("incomplete runnable corridor geometry")
    for part in (root, extension):
        size = len(part["route"])
        if (any(len(part[k]) != size for k in ("rotations", "lane_widths"))
                or not part["road_ids"] or any(type(x) is not int for x in part["road_ids"])
                or any(not finite(x) or x <= 0 for x in part["lane_widths"])
                or any(len(p) != 3 or not all(map(finite, p))
                       for k in ("route", "rotations") for p in part[k])):
            raise ValueError("invalid runnable corridor samples")
    physics = _scripts().matrix._root_physics(root)
    validate_launch_geometry_v3(root, physics["ego_speed_mps"], root["prehistory_s"])


def _verify_manifest(reg, stage, manifest, official_xmls=None, xodr_by_town=None):
    from . import dev_manifest_v2
    from .overlay_screen import _scripts
    from .selection_v3 import verify_fresh_selection_v3_manifest
    proof = reg["cross_manifest_exclusion_evidence"]
    source = reg["source_manifest_digests"][stage]
    if manifest["sha256"] != source:
        raise ValueError("unregistered or swapped " + stage + " manifest")
    if stage == _SELECTION:
        verify_fresh_selection_v3_manifest(manifest, official_xmls=official_xmls, xodr_by_town=xodr_by_town,
                                           expected_excluded_digests=proof["excluded_manifest_digests"])
    elif stage == _REPLICATION:
        critical._verify(manifest, official_xmls=official_xmls)
    elif stage == _CONFIRMATION:
        dev_manifest_v2._verify(manifest, official_xmls=official_xmls)
    elif stage == _CERT:
        from .cert_cohort_adapter import build_cert_expected_assignment_map
        from .selection_v3 import exclusion_geometry_row, verify_certification_disjointness_v3
        # Match the adapter projection from registration, then check all slots
        # including the reserves that are absent from the runnable roots.
        if make_packet_digest(manifest) != proof["cert_projection_digest"]:
            raise ValueError("certification projection differs from unopened source")
        selection = decode_msg(proof["selection_manifest_json"])
        slots = manifest["primary_slots"] + manifest["reserves"]
        verify_certification_disjointness_v3(map(exclusion_geometry_row, slots), selection["exclusion_geometry"])
        assignment_map_digest(build_cert_expected_assignment_map(manifest))
    else:
        raise ValueError("unknown v3 evaluation stage")
    roots = _assignments(manifest, stage)
    _validate_roots(roots, stage, proof)
    if compute_stage_manifest_digest_v3(source, stage, canonical_digest(roots)) != (
            reg["stage_specific_manifest_digests"][stage]):
        raise ValueError("stage projection does not match registered assignment")
    for root in _scripts().matrix._partition_roots(manifest, stage):
        _check_runnable(root)


@lru_cache(maxsize=1)
def _original_sources(project, commit):
    from .overlay_screen import source_hashes_at
    return source_hashes_at(project, commit)


def _policy_seal(reg, name, sources, *, verify_original=True):
    """Reconstruct the full policy identity at registration, before opening a shard."""
    from .overlay_screen import _scripts
    binding = reg["policy_bindings"][name]
    if binding["include_lane_geometry"] is not True:
        raise ValueError("v3 requires uniform lane geometry")
    settings = binding["settings"]
    arm = _TREE if name in (_PARENT, _SUCCESSOR) else name
    manifest = dict(settings=settings, sources=sources, code_commit=reg["executable_commit"],
                    native_backend=reg["native_backend"])
    reset = binding["worker_reset"]
    if reset["native_backend"] != reg["native_backend"]:
        raise ValueError("unattested worker backend")
    if name == "B5" and (settings["library_version"] != "v2"
                         or settings.get("lane_verifier_version", "legacy") != "legacy"):
        raise ValueError("noncanonical B5 comparator")
    if arm == _TREE:
        entry = reg["entrants"][name]
        if (settings["library_version"] != "v3" or settings.get("allow_learned_residual")
                or settings.get("discover_prior_probe")
                or any(settings[k] != entry[k] for k in ("tree_sha256", "leaf_support_sha256"))):
            raise ValueError("unbound tree or support")
    upgraded = any(settings.get(k) is True for k in ("enable_owned_revision", "enable_protective_handoff"))
    if upgraded != (name == _SUCCESSOR):
        raise ValueError("V4.2 settings or frozen reference substitution")
    seal = _scripts().matrix._recorded_seal(arm, reset, manifest)
    if seal.digest() != reg["active_seals"][name]:
        raise ValueError("unregistered active policy seal")
    if verify_original and name != _SUCCESSOR:
        from .overlay_screen import PROJECT, PIN
        original = dict(settings=settings, code_commit=PIN, sources=_original_sources(PROJECT, PIN))
        expected = (reg["entrants"][name]["original_policy_seal"] if name == _PARENT
                    else reg["comparator_seals"][name])
        if _scripts().matrix._recorded_seal(arm, reset, original).digest() != expected:
            raise ValueError("changed frozen comparator or parent worker settings")
    return seal


@_checked
def validate_overlay_registration_v3(registration, *, allow_synthetic_identities=False):
    from . import overlay_screen as screen
    reg = deepcopy(_read(registration))
    required = dict(schema="turn10-overlay-registration-v3/1", protocol_version="v3",
                    protocol_digest=OVERLAY_PROTOCOL_V3_DIGEST, preset="joint_95", retention_contract="option_b",
                    roster=list(_ROSTER), automatic_stage3=False, eps_n=.05, eps_r=.05,
                    **JOINT_95_CERT_ALLOCATION)
    if (any(reg.get(k) != v for k, v in required.items()) or reg["automatic_stage3"] is not False
            or reg.get("cert_allocation", "joint_95") != "joint_95"
            or reg.get("min_b5_retention", .70) != .70 or reg.get("max_exposure_harm", .25) != .25
            or reg.get("harm_limit_each", .05) != .05 or "seal_migration" in reg):
        raise ValueError("invalid v3 protocol or roster")
    if reg["fallback_allowed"] is not False or reg["follower_cohort"] not in screen._scripts().matrix.FOLLOWER_COHORTS:
        raise ValueError("invalid v3 fallback policy or follower cohort")
    live = compute_runtime_dependency_digest_v3(screen.PROJECT, expected_native_backend=reg["native_backend"])
    sources = screen.source_hashes_at(screen.PROJECT, None)
    if (live != reg["runtime_dependency_digest"] or reg["executable_digest"] != make_packet_digest(sources)
            or any(reg[k] != reg["native_backend"] for k in ("expected_native_backend", "native_backend_seal") if k in reg)
            or reg["executable_commit"] != screen._git(screen.PROJECT, "rev-parse", "HEAD").decode().strip()):
        raise ValueError("v3 executable or runtime dependency mismatch")
    pins = reg["stage_specific_manifest_digests"]
    if set(pins) != set(_FAMILY_COUNTS) or len(set(pins.values())) != len(_FAMILY_COUNTS):
        raise ValueError("expected seven distinct stage manifest pins")
    for digest in (*pins.values(), reg["selection_public_key"], reg["excluded_family_uids_digest"],
                   reg["cert_canonical_sha256"], reg["sampling_frame_digest"]):
        _digest(digest)
    if not ed25519_valid_public_key(bytes.fromhex(reg["selection_public_key"])):
        raise ValueError("invalid Ed25519 registration key")
    proof = reg["cross_manifest_exclusion_evidence"]
    if (canonical_digest(proof) != reg["cross_manifest_exclusion_digest"]
            or proof["cert_canonical_sha256"] != reg["cert_canonical_sha256"]
            or proof["sampling_frame_digest"] != reg["sampling_frame_digest"]):
        raise ValueError("cross-manifest exclusion digest mismatch")
    _check_exclusion(proof, pins, reg["source_manifest_digests"])
    entrants = reg["entrants"]
    if (set(entrants) != {_PARENT, _SUCCESSOR} or set(reg["comparator_seals"]) != set(screen.COMPARATORS)
            or set(reg["active_seals"]) != set(_ROSTER) or len(set(reg["active_seals"].values())) != 5
            or set(reg["policy_bindings"]) != set(_ROSTER)
            or set(entrants[_SUCCESSOR]) != {"tree_sha256", "leaf_support_sha256"}
            or set(entrants[_PARENT]) != {"tree_sha256", "leaf_support_sha256", "original_policy_seal"}):
        raise ValueError("expected frozen comparators, T1 and exactly one V4.2 entrant")
    if allow_synthetic_identities is not True and (
            reg["comparator_seals"] != screen.AUTHORITATIVE_5664036_COMPARATORS
            or any(entrants[_PARENT][k] != v for k, v in screen.AUTHORITATIVE_5664036_ENTRANTS[_PARENT].items())):
        raise ValueError("unregistered original comparator or T1 identity")
    for name in _ROSTER:
        _policy_seal(reg, name, sources, verify_original=allow_synthetic_identities is not True)
    qual = reg["qualification"]
    if (canonical_digest(qual) != reg["qualification_digest"]
            or qual["name"] != _SUCCESSOR or qual["active_policy_seal"] != reg["active_seals"][_SUCCESSOR]
            or qual["protocol_digest"] != OVERLAY_PROTOCOL_V3_SPEC["qualification_protocol_digest"]
            or qual["runtime_dependency_digest"] != live or set(qual["stages"]) != {"discover", "dev_criticality"}):
        raise ValueError("unregistered V4.2 qualification")
    for stage, row in qual["stages"].items():
        cells = screen.STAGE_CELLS[stage]
        edges = row["direct_pair_couplings"][stage]
        if (set(row["direct_pair_couplings"]) != {stage}
                or any(type(row[k]) is not int for k in
                       ("root_count", "cells_per_arm", "direct_edge_count", "family_count"))
                or row["status"] != "QUALIFIED_STANDALONE_OVERLAY" or row["failed_gates"] != []
                or row["root_count"] != cells // 4 or row["cells_per_arm"] != cells
                or row["direct_edge_count"] != cells * 4 or row["family_count"] != cells // 16
                or row["active_policy_seal"] != reg["active_seals"][_SUCCESSOR]
                or any(row[key] != value for key, value in entrants[_SUCCESSOR].items())
                or row["runtime_dependency_digest"] != live or row["protocol_digest"] != qual["protocol_digest"]
                or screen._family_set(row["family_uids"], cells // 16) != set(proof["qualification_families"][stage])
                or set(edges) != set(screen._DIRECT_PAIRS) - {"parent_to_candidate"}
                or any(type(e["expected"]) is not int or type(e["coupled"]) is not int
                       or e["expected"] != cells or e["coupled"] != cells or e["missing"] != []
                       or e["uncoupled"] != {} or type(e["diverged"]) is not int or not 0 <= e["diverged"] <= cells
                       for e in edges.values())
                or row["net_verified_ER"] < 0
                or edges["emergency_to_candidate"]["diverged"] < row["net_verified_E"] + row["net_verified_ER"]
                or row["manifest_sha256"] != reg["source_manifest_digests"][stage] or screen._qualification_failures(row)):
            raise ValueError("failed V4.2 DEV qualification")
        screen._check_effects(row)
    return reg


def _check_trajectory_bounds(row, safe):
    uid = row["attempt_uid"]
    if (type(safe) is not bool or any(type(row[k]) is not int or row[k] < 0 for k in _CLOCKS)
            or not 1 <= row["n_ticks"] <= _MAX_TICKS or safe and row["n_ticks"] < _MIN_SAFE_TICKS
            or row["first_decision_frame"] != row["observation_start_frame"]
            or row["last_applied_frame"] != row["first_decision_frame"] + row["n_ticks"]
            or type(uid) is not str or not uid or uid != uid.strip() or not uid.isprintable()):
        raise ValueError("invalid observed trajectory bounds or attempt")


def _trajectory_source_digest(row, events):
    # The payload commits the validated trace and both raw sensor logs. Keep
    # every normalized (tick, role, actor ID, impulse) callback, even duplicates.
    source = {k: row[k] for k in (*_CLOCKS, "attempt_uid", "trajectory_payload_digest")}
    return make_packet_digest(dict(source, normalized_contacts=events))


def _arm_evidence(row):
    # Keep the complete native profile, including raw actor IDs and impulses.
    # The v3 field names are explicit aliases verified against its canonical form.
    profile = row["contact_profile"].to_dict()
    profile.update(events=profile["raw_events"], n_events=profile["event_count"],
                   event_digest=profile["raw_events_digest"])
    evidence = dict(row["trajectory"], safe=row["safe"], legal=row["legal"],
                    rescue_eligible=row["rescue_eligible"], contact_profile=profile)
    return dict(evidence, trajectory_digest=make_packet_digest(evidence))


def _outcome(episode, family, regime, row, burden=0.):
    evidence = dict(row)
    digest = evidence.pop("trajectory_digest")
    _digest(digest)
    _digest(evidence["trajectory_payload_digest"])
    if (set(evidence) != {*_CLOCKS, "attempt_uid", "trajectory_payload_digest", "trajectory_source_digest",
                          "safe", "legal", "rescue_eligible", "contact_profile"}
            or evidence["trajectory_payload_digest"] == "0" * 64):
        raise ValueError("invalid trajectory evidence")
    _check_trajectory_bounds(row, row["safe"])
    data = dict(row["contact_profile"])
    events, count, event_digest = data.pop("events"), data.pop("n_events"), data.pop("event_digest")
    profile = ContactProfile.from_dict(data)
    first = profile.first_tick
    if (profile.raw_events is None or type(events) is not list
            or type(count) is not int or count != profile.event_count
            or event_digest != profile.raw_events_digest or make_packet_digest(events) != event_digest
            or first is not None and (not events or not 0 <= first <= row["n_ticks"]
                                      or profile.followup_ticks != max(0, row["n_ticks"] - first - 1))
            or any(event[0] > row["n_ticks"] for event in profile.raw_events)
            or type(row["legal"]) is not bool or row["safe"] and not row["legal"]
            or type(row["rescue_eligible"]) is not bool or row["rescue_eligible"] and first is None):
        raise ValueError("missing or inconsistent eligibility and contact clock")
    if row["trajectory_source_digest"] != _trajectory_source_digest(row, profile.raw_events):
        raise ValueError("trajectory source digest mismatch")
    if digest != make_packet_digest(evidence):
        raise ValueError("trajectory commitment mismatch")
    return DevEpisodeOutcome(episode, family, regime, row["safe"], contact_profile=profile,
                             legal=row["legal"], rescue_eligible=row["rescue_eligible"], burden=burden)


def _edge(raw, left, right, left_bounds, right_bounds):
    receipt = EpisodeCouplingOutcome(**raw)
    if receipt.diverged:
        tick, applied = receipt.first_divergence_tick, receipt.first_divergence_applied_frame
        # Divergence and application use the two arms' relative clocks.
        if not 0 <= tick < min(left_bounds["n_ticks"], right_bounds["n_ticks"]) or applied != tick + 1:
            raise ValueError("divergence outside observed trajectory")
    elif left_bounds["n_ticks"] != right_bounds["n_ticks"]:
        raise ValueError("unmatched nondivergent trajectory horizons")
    if (not receipt.coupled_through_divergence
            or receipt.reason != ("applied_divergence" if receipt.diverged else "no_divergence")
            or not _consistent_endpoints(left, right, receipt)):
        raise ValueError("uncoupled or inconsistent direct edge")
    return receipt


def _certificate(reg, panels, pairs, roots, verdict):
    from .overlay_screen import PROJECT, _dual_rows, source_hashes_at
    seal = _policy_seal(reg, _SUCCESSOR, source_hashes_at(PROJECT, None))
    assignments = {f"{uid}/{r}/exogenous": (s["family_uid"], s["corridor_uid"], uid, s["mechanism"],
                                             r, "exogenous", s["criticality_stratum"],
                                             make_packet_digest(s["criticality_profile"]))
                   for uid, s in roots.items() for r in REGIMES}
    # The statistical component is unchanged. Validate it under its own
    # contract before enclosing the recomputed statistics in the v3 receipt.
    cert = certify_incremental_overlay_policy(
        seal, _dual_rows(panels, pairs, seal.digest(), roots), expected_assignment_map=assignments,
        require_emergency_native_pair=True, delta_by_regime=dict.fromkeys(REGIMES, .05),
        retention_contract="option_b", **JOINT_95_CERT_ALLOCATION)
    cert.validate_statistics(expected_assignment_map=assignments)
    e = cert.regime_reports["E"]
    net = len(e.newly_protected) - len(e.newly_lost)
    if (cert.retention_report != verdict.retention_report or net != verdict.net_verified_E
            or not cert.assignment_map_verified or not cert.four_edges_verified or not cert.causal_clocks_verified
            or e.n_roots != 120 or e.n_episodes != 480):
        raise ValueError("inconsistent certification evidence")
    return dict(cert_allocation="joint_95", W_net=net, incremental_certification=cert.to_dict())


def _score(reg, stage, roots, episodes):
    """Rebuild all effects, harms, retention IDs and direct edges from the ledger."""
    from .overlay_screen import ARMS, _DIRECT_PAIRS, _pair_report
    _validate_roots(roots, stage, reg["cross_manifest_exclusion_evidence"])
    selection = stage == _SELECTION
    arms = ARMS | {"parent"} if selection else ARMS
    regimes = OVERLAY_PROTOCOL_V3_SPEC["regimes"][stage]
    expected = {f"{uid}/{r}/exogenous" for uid in roots for r in regimes}
    if set(episodes) != expected or len(episodes) != _LAYOUT[stage][2]:
        raise ValueError("missing or unexpected episode evidence")
    edges = {name: pair for name, pair in _DIRECT_PAIRS.items() if set(pair) <= arms}
    outcomes, pairs = {arm: {} for arm in arms}, {name: {} for name in edges}
    panels = {}
    lost, headroom, gains = [], set(), set()
    for episode in sorted(expected):
        uid, regime, timing = episode.split("/")
        family = roots[uid]["family_uid"]
        cell = episodes[episode]
        if (set(cell) != {"arms", "edges", "burden"} or set(cell["arms"]) != arms
                or set(cell["edges"]) != set(edges) or regime not in ("N", "R") and cell["burden"] != 0):
            raise ValueError("missing or unexpected arm or direct edge")
        panel = panels[uid, regime, timing] = {}
        for arm, row in cell["arms"].items():
            outcome = _outcome(episode, family, regime, row, cell["burden"] if arm == _TREE else 0.)
            outcomes[arm][episode] = outcome
            panel[arm] = dict(row, family_uid=family, contact_profile=outcome.contact_profile)
        for name, (left, right) in edges.items():
            pairs[name][episode] = _edge(cell["edges"][name], outcomes[left][episode], outcomes[right][episode],
                                         cell["arms"][left], cell["arms"][right])
        if selection:
            m, parent, trial = (outcomes[a][episode] for a in ("B0_emg", "parent", _TREE))
            if parent.safe and not trial.safe:
                lost.append(episode)
            if regime == "E" and not parent.safe and parent.rescue_eligible:
                headroom.add(family)
                if (not m.safe and m.rescue_eligible
                        and _eligible_rescue(m, trial, pairs["emergency_to_candidate"][episode])
                        and _eligible_rescue(parent, trial, pairs["parent_to_candidate"][episode])):
                    gains.add(family)

    parent_pairs = pairs.pop("parent_to_candidate", None)
    binding = stage in OVERLAY_PROTOCOL_V3_SPEC["retention"]["binding"]
    verdict = qualify_standalone_overlay(
        outcomes["B0"].values(), outcomes["B0_emg"].values(), outcomes[_TREE].values(),
        b5_outcomes=outcomes["B5"].values(), pair_couplings=pairs,
        retention_contract="option_b" if binding else "descriptive")
    retention = verdict.retention_report
    if verdict.missing_pairs or verdict.uncoupled_pairs or retention is None:
        raise ValueError("incomplete direct comparison evidence")
    failed = list(verdict.failed_gates)
    if binding and (retention.incremental_B_pass is not True or not retention.pooled_denominator):
        failed.append("option_b")
    extra = {}
    if selection:
        extra.update(parent_headroom_families=sorted(headroom), incremental_parent_families=sorted(gains),
                     lost_parent_episodes=lost, parent_direct_edges=len(parent_pairs))
        if lost:
            failed.append("lost_parent_safety")
        if len(gains) < 2:
            failed.append("parent_family_gain")
    if stage == _CERT:
        extra.update(_certificate(reg, panels, pairs, roots, verdict))
        if not extra["incremental_certification"]["approved"] or extra["W_net"] < 120:
            failed.append("joint_95")
    status = _PASSED[stage] if not failed else "REJECTED"
    if selection:
        if len(headroom) < 2:
            status = "INCONCLUSIVE_PARENT_HEADROOM"
        elif failed:
            status = "STOP_NO_WINNER"
    summary = verdict.to_dict()
    # The component's v2 status/score does not decide v3 parent-relative gates.
    summary.pop("overlay_score")
    summary.update(status=status, failed_gates=failed, protocol_version="v3",
                   protocol_digest=OVERLAY_PROTOCOL_V3_DIGEST, **extra,
                   direct_pair_couplings=_pair_report({stage: pairs})["direct_pair_couplings"],
                   direct_edge_count=4 * len(episodes), cells_per_arm=len(episodes), root_count=len(roots),
                   family_count=_LAYOUT[stage][0], panel_complete=True, support_ok=True,
                   legality_ok="legality" not in failed, burden_report=dict(c_n=verdict.c_n, c_r=verdict.c_r))
    return summary


def _episode_ledger(design, panels, *, support_ok):
    from .overlay_screen import ARMS, _direct_pairs, _scripts
    matrix = _scripts().matrix
    stage = design.stage
    arms = ARMS | {"parent"} if stage == _SELECTION else ARMS
    if (support_ok is not True or set(panels) != design.expected
            or any(set(panel) != arms for panel in panels.values())):
        raise ValueError("incomplete panel or unsupported policy")
    pairs = _direct_pairs(panels, design.expected, arms)
    episodes = {}
    for key, panel in sorted(panels.items()):
        uid, regime, _ = key
        episode = "/".join(key)
        burden = 0.
        if regime in ("N", "R"):
            speed = matrix._root_physics(design.roots[uid])["ego_speed_mps"]
            burden = matrix.telemetry.compute_legacy_profile_burden(
                panel["B0"]["motion"], panel[_TREE]["motion"], v_ref=speed)
        if any(receipts[episode] is None for receipts in pairs.values()):
            raise ValueError("missing per-episode direct edge")
        episodes[episode] = dict(
            burden=burden, edges={name: asdict(rows[episode]) for name, rows in pairs.items()},
            arms={a: _arm_evidence(r) for a, r in panel.items()})
    return episodes


def evaluate_panel_v3(design, panels, *, support_ok):
    episodes = _episode_ledger(design, panels, support_ok=support_ok)
    roots = _assignments(design.manifest, design.stage)
    return dict(_score(design.registration, design.stage, roots, episodes), roots=roots, episodes=episodes,
                shard_evidence_digests=sorted(design.shard_evidence_digests))


def _metadata(reg, stage, ancestry):
    from .overlay_screen import _registration_digest
    names = _ROSTER if stage == _SELECTION else (*_ROSTER[:3], _SUCCESSOR)
    return dict(schema=_RECEIPTS[stage] + "_v3/1", partition=stage, automatic_stage3=False,
                registration_digest=_registration_digest(reg), qualification_digest=reg["qualification_digest"],
                manifest_sha256=reg["source_manifest_digests"][stage],
                stage_manifest_digest=reg["stage_specific_manifest_digests"][stage],
                follower_cohort=reg["follower_cohort"], include_lane_geometry=True,
                cross_manifest_exclusion_digest=reg["cross_manifest_exclusion_digest"],
                native_backend=deepcopy(reg["native_backend"]), runtime_dependency_digest=reg["runtime_dependency_digest"],
                policy_seals={name: reg["active_seals"][name] for name in names},
                active_policy_seal=reg["active_seals"][_SUCCESSOR],
                tree_sha256=reg["entrants"][_SUCCESSOR]["tree_sha256"],
                leaf_support_sha256=reg["entrants"][_SUCCESSOR]["leaf_support_sha256"], **ancestry)


def _sign_receipt(reg, receipt, signing_key):
    message = bytes.fromhex(canonical_digest(receipt))
    if isinstance(signing_key, str) and len(signing_key) == 64:
        signing_key = bytes.fromhex(signing_key)
    if isinstance(signing_key, bytes):
        signature = ed25519_sign(signing_key, message)
    else:
        from ._ed25519_v3 import _backend
        if _backend is None or not isinstance(signing_key, _backend.Ed25519PrivateKey):
            raise ValueError("stage requires the registered Ed25519 signing key")
        signature = signing_key.sign(message)
    if not ed25519_verify(bytes.fromhex(reg["selection_public_key"]), message, signature):
        raise ValueError("signing key does not match the registered Ed25519 public key")
    receipt["signature"] = signature.hex()


def _verify_signature(reg, receipt):
    unsigned = dict(receipt)
    signature = unsigned.pop("signature", None)
    if (not isinstance(signature, str) or len(signature) != 128
            or not ed25519_verify(bytes.fromhex(reg["selection_public_key"]),
                                  bytes.fromhex(canonical_digest(unsigned)), bytes.fromhex(signature))):
        raise ValueError("invalid Ed25519 stage signature")


def _issue(reg, stage, ancestry, result, signing_key=None):
    report = dict(result, **_metadata(reg, stage, ancestry))
    report["winner_name"] = _SUCCESSOR if report["status"] == _PASSED[stage] else None
    _sign_receipt(reg, report, signing_key)
    report[_RECEIPTS[stage] + "_digest"] = canonical_digest(report)
    return report


def _check_receipt(reg, stage, receipt, ancestry, expected_lock_digest, stage_shards=None):
    from .overlay_screen import _lock_pin
    row = dict(_read(receipt))
    if stage == _SELECTION and "selection_lock_v3" in row:
        if (set(row) != {"status", "automatic_stage3", "selection_lock_v3"}
                or row["status"] != _PASSED[stage] or row["automatic_stage3"] is not False):
            raise ValueError("invalid Selection envelope")
        row = dict(row["selection_lock_v3"])
    field = _RECEIPTS[stage] + "_digest"
    digest = row.pop(field)
    if stage == _SELECTION and digest != _lock_pin(reg, expected_lock_digest):
        raise ValueError("independent Selection lock digest mismatch")
    if (row["status"] != _PASSED[stage] or row["winner_name"] != _SUCCESSOR
            or row["native_backend"] != reg["native_backend"] or canonical_digest(row) != digest):
        raise ValueError("failed, altered or substituted " + _RECEIPTS[stage])
    _verify_signature(reg, row)
    row.pop("signature")
    shards = row.pop("shard_evidence_digests")
    if type(shards) is not list or not shards or shards != sorted(shards) or "0" * 64 in shards:
        raise ValueError("invalid v3 shard evidence digests")
    for pin in shards:
        _digest(pin)
    roots, episodes = row.pop("roots"), row.pop("episodes")
    expected = dict(_score(reg, stage, roots, episodes), **_metadata(reg, stage, ancestry), winner_name=_SUCCESSOR)
    if (expected["status"] != _PASSED[stage] or canonical_digest(expected) != canonical_digest(row)
            or stage != _SELECTION and expected["retention_report"]["incremental_B_pass"] is not True):
        raise ValueError("contradictory " + _RECEIPTS[stage] + " evidence")
    if stage_shards is not None:
        _verify_stage_shards(reg, stage, stage_shards[stage], shards, episodes)
    return {field: digest}


def _chain(reg, stage, selection_lock, replication_report, confirmation_report, expected_lock_digest,
           stage_shards=None):
    provided = {_SELECTION: selection_lock, _REPLICATION: replication_report, _CONFIRMATION: confirmation_report}
    ancestry = {}
    if stage not in _LAYOUT:
        raise ValueError("unknown v3 stage")
    for previous in provided:
        required = tuple(_LAYOUT).index(previous) < tuple(_LAYOUT).index(stage)
        if required != (provided[previous] is not None):
            raise ValueError(("missing " if required else "unexpected ") + _RECEIPTS[previous])
    for previous, receipt in provided.items():
        if receipt is not None:
            ancestry.update(_check_receipt(reg, previous, receipt, ancestry, expected_lock_digest, stage_shards))
    return ancestry


@_checked
def validate_selection_lock_v3(selection_lock, registration, *, expected_lock_digest=None):
    reg = validate_overlay_registration_v3(registration)
    _chain(reg, _REPLICATION, selection_lock, None, None, expected_lock_digest)
    return _SUCCESSOR


@_checked
def validate_replication_report_v3(replication_report, registration, *, selection_lock, expected_lock_digest=None):
    reg = validate_overlay_registration_v3(registration)
    _chain(reg, _CONFIRMATION, selection_lock, replication_report, None, expected_lock_digest)
    return _SUCCESSOR


@_checked
def validate_confirmation_report_v3(confirmation_report, registration, *, selection_lock, replication_report,
                                    expected_lock_digest=None):
    reg = validate_overlay_registration_v3(registration)
    _chain(reg, _CERT, selection_lock, replication_report, confirmation_report, expected_lock_digest)
    return _SUCCESSOR


def _check_plans(reg, stage, plans):
    from .contingency_arms import UnifiedContingencyExecutor
    from .overlay_screen import PROJECT, _scripts, source_hashes_at, verify_support
    sources = source_hashes_at(PROJECT, None)
    if not plans:
        raise ValueError("empty v3 collection plan")
    for arm, config, seal in plans:
        if (seal["native_backend"] != reg["native_backend"] or seal["sources"] != sources
                or seal["code_commit"] != reg["executable_commit"]):
            raise ValueError("plan executable or native backend mismatch")
        executor = UnifiedContingencyExecutor.from_reset_config(config)
        settings = seal["settings"]
        run = dict(config=config, native_backend=seal["native_backend"], settings_digest=executor.settings_digest,
                   prior_sha256=executor.prior_sha256, tree_sha256=executor.tree_sha256,
                   tree_file_sha256=settings.get("tree_file_sha256"), support_digest=settings.get("leaf_support_sha256"),
                   **executor.authority_settings())
        digest = _scripts().matrix._recorded_seal(arm, run, seal).digest()
        names = [_SUCCESSOR, _PARENT] if stage == _SELECTION else [_SUCCESSOR]
        if arm == _TREE:
            match = [name for name in names if reg["active_seals"][name] == digest]
            if not match:
                raise ValueError("unregistered or substituted candidate")
            verify_support(reg["entrants"][match[0]], (config["tree_json_path"], config["leaf_support_path"]))
        elif arm not in _ROSTER[:3] or reg["active_seals"][arm] != digest:
            raise ValueError("unregistered comparator")


@_checked
def preflight_overlay_v3(partition, *, registration, selection_lock=None, replication_report=None,
                         confirmation_report=None, expected_lock_digest=None, manifest=None, manifest_digest=None,
                         plans=None, official_xmls=None, xodr_by_town=None,
                         follower_cohort="continuous_gap_delayed"):
    """The first pass can verify prerequisites without even opening a design."""
    reg = validate_overlay_registration_v3(registration)
    _chain(reg, partition, selection_lock, replication_report, confirmation_report, expected_lock_digest)
    if follower_cohort != reg["follower_cohort"]:
        raise ValueError("unregistered v3 follower cohort")
    if manifest_digest is not None and manifest_digest != reg["source_manifest_digests"][partition]:
        raise ValueError("wrong v3 stage manifest pin")
    if manifest is not None:
        _verify_manifest(reg, partition, _read(manifest), official_xmls, xodr_by_town)
    if plans is not None:
        if manifest is None:
            raise ValueError("v3 plan requires a verified manifest")
        _check_plans(reg, partition, plans)
    return reg


def _support(reg, name, paths):
    from .overlay_screen import verify_support
    if isinstance(paths, Mapping):
        paths = paths[name]
    return verify_support(reg["entrants"][name], paths)


def _selection_panels(design, reference_shards, candidate_shards_by_name, supports):
    from .overlay_screen import COMPARATORS
    panels, _, _ = design.load(reference_shards, COMPARATORS)
    for name, label in ((_PARENT, "parent"), (_SUCCESSOR, _TREE)):
        rows, _, _ = design.load(candidate_shards_by_name[name], (_TREE,), candidate=name, support=supports[name])
        for key, panel in panels.items():
            panel[label] = rows[key][_TREE]
    return panels


def _verify_stage_shards(reg, stage, paths, digests, episodes):
    """Replay the registered design and worker identities against independent files."""
    from .overlay_screen import ARMS, COMPARATORS, OverlayPanelV3, _paths
    from .selection_v3 import certification_projection_v3
    selection = decode_msg(reg["cross_manifest_exclusion_evidence"]["selection_manifest_json"])
    manifest = selection if stage == _SELECTION else selection["exclusion_sources"][_SOURCE[stage]]
    if stage == _CERT:
        manifest = certification_projection_v3(manifest)
    _verify_manifest(reg, stage, manifest)
    design = OverlayPanelV3(stage, manifest, reg)

    def support(name):
        reset = reg["policy_bindings"][name]["worker_reset"]
        return {k: reset[k] for k in ("tree_sha256", "tree_file_sha256", "support_digest",
                                      "leaf_support_digest", "compiled_bytecode_digest", "authority_mode")}

    if stage == _SELECTION:
        if not isinstance(paths, Mapping) or set(paths) != set(_ROSTER):
            raise ValueError("Selection replay requires shards for all five registered policies")
        refs = {name: paths[name] for name in COMPARATORS}
        panels = _selection_panels(design, refs, paths, {n: support(n) for n in (_PARENT, _SUCCESSOR)})
    else:
        if isinstance(paths, Mapping):
            if set(paths) != {*COMPARATORS, _SUCCESSOR}:
                raise ValueError("locked replay requires shards for the four registered policies")
            paths = [p for name in (*COMPARATORS, _SUCCESSOR) for p in _paths(paths[name])]
        panels, _, _ = design.load(paths, ARMS, candidate=_SUCCESSOR, support=support(_SUCCESSOR))
    if sorted(design.shard_evidence_digests) != digests:
        raise ValueError(stage + " raw shard SHA-256 mismatch")
    replay = _episode_ledger(design, panels, support_ok=True)
    if make_packet_digest(replay) != make_packet_digest(episodes):
        raise ValueError(stage + " trajectory evidence differs from raw shards")


@_checked
def evaluate_overlay_selection_v3(registration, selection_manifest, reference_shards, candidate_shards_by_name, *,
                                  tree_and_support_paths, signing_key, official_xmls=None, xodr_by_town=None,
                                  follower_cohort="continuous_gap_delayed"):
    """Simultaneously score the frozen T1 and one successor against the same comparators."""
    from .overlay_screen import OverlayPanelV3
    manifest = _read(selection_manifest)
    reg = preflight_overlay_v3(_SELECTION, registration=registration, manifest=manifest,
                                official_xmls=official_xmls, xodr_by_town=xodr_by_town,
                                follower_cohort=follower_cohort)
    names = {_PARENT, _SUCCESSOR}
    if set(candidate_shards_by_name) != names or set(tree_and_support_paths) != names:
        raise ValueError("expected exactly the frozen parent and V4.2")
    supports = {n: _support(reg, n, tree_and_support_paths) for n in names}
    design = OverlayPanelV3(_SELECTION, manifest, reg)
    panels = _selection_panels(design, reference_shards, candidate_shards_by_name, supports)
    result = design.evaluate(panels, support_ok=True)
    lock = _issue(reg, _SELECTION, {}, result, signing_key)
    return dict(status=lock["status"], automatic_stage3=False, selection_lock_v3=lock)


@_checked
def aggregate_overlay_v3(paths, manifest, partition, *, registration, selection_lock=None,
                         replication_report=None, confirmation_report=None, expected_lock_digest=None,
                         tree_and_support_paths=None, official_xmls=None, signing_key=None):
    """Validate all upstream receipts before accessing the current stage's shards."""
    from .overlay_screen import ARMS, OverlayPanelV3
    if partition not in (_REPLICATION, _CONFIRMATION, _CERT):
        raise ValueError("Selection requires evaluate_overlay_selection_v3")
    reg = validate_overlay_registration_v3(registration)
    ancestry = _chain(reg, partition, selection_lock, replication_report, confirmation_report, expected_lock_digest)
    manifest = _read(manifest)
    _verify_manifest(reg, partition, manifest, official_xmls)
    if isinstance(tree_and_support_paths, Mapping) and set(tree_and_support_paths) != {_SUCCESSOR}:
        raise ValueError("locked candidate substitution")
    support = _support(reg, _SUCCESSOR, tree_and_support_paths)
    design = OverlayPanelV3(partition, manifest, reg)
    panels, _, _ = design.load(paths, ARMS, candidate=_SUCCESSOR, support=support)
    return _issue(reg, partition, ancestry, design.evaluate(panels, support_ok=True), signing_key)


def _combined(reference_shards, candidate_shards):
    from .overlay_screen import _paths
    if isinstance(candidate_shards, Mapping):
        if set(candidate_shards) != {_SUCCESSOR}:
            raise ValueError("candidate substitution")
        candidate_shards = candidate_shards[_SUCCESSOR]
    return _paths(reference_shards) + _paths(candidate_shards)


def evaluate_locked_overlay_replication_v3(registration, selection_lock, replication_manifest, reference_shards,
                                           candidate_shards, *, tree_and_support_paths, expected_lock_digest=None,
                                           official_xmls=None, signing_key=None):
    return aggregate_overlay_v3(
        _combined(reference_shards, candidate_shards), replication_manifest, _REPLICATION,
        registration=registration, selection_lock=selection_lock, tree_and_support_paths=tree_and_support_paths,
        expected_lock_digest=expected_lock_digest, official_xmls=official_xmls, signing_key=signing_key)


def evaluate_locked_overlay_confirmation_v3(registration, selection_lock, confirmation_manifest, reference_shards,
                                            candidate_shards, *, replication_report=None, tree_and_support_paths,
                                            expected_lock_digest=None, official_xmls=None, signing_key=None):
    return aggregate_overlay_v3(
        _combined(reference_shards, candidate_shards), confirmation_manifest, _CONFIRMATION,
        registration=registration, selection_lock=selection_lock, replication_report=replication_report,
        tree_and_support_paths=tree_and_support_paths, expected_lock_digest=expected_lock_digest,
        official_xmls=official_xmls, signing_key=signing_key)


def evaluate_incremental_overlay_release_v3(confirmation_report=None, certificate=None, *, registration,
                                            selection_lock=None, replication_report=None, expected_lock_digest=None,
                                            stage_shards=None):
    """Optionally replay all four stages from files keyed by stage and registered policy."""
    from .overlay_screen import _INVALID_INPUT
    try:
        reg = validate_overlay_registration_v3(registration)
        if stage_shards is not None and (not isinstance(stage_shards, Mapping) or set(stage_shards) != set(_LAYOUT)):
            raise ValueError("raw shard replay requires all four stages")
        ancestry = _chain(reg, _CERT, selection_lock, replication_report, confirmation_report, expected_lock_digest,
                          stage_shards)
        _check_receipt(reg, _CERT, certificate, ancestry, expected_lock_digest, stage_shards)
    except _INVALID_INPUT as exc:
        return dict(status="REJECTED", failed_gates=[str(exc)])
    return dict(status="CERTIFIED_WITHIN_SCOPE", failed_gates=[], winner_name=_SUCCESSOR,
                active_policy_seal=reg["active_seals"][_SUCCESSOR])
