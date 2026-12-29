"""Prospective Stage 1 adjudication from finalized, matched matrix rows.

The registration pins one design, all policy identities and the signing key
before observation. Reports commit the observations used in scoring. Validation
replays the original rows so even a re-signed summary cannot replace evidence.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from math import fsum

from . import dev_criticality_v1 as critical
from . import overlay_screen as screen
from ._ed25519_v3 import ed25519_valid_public_key
from .canonical import canonical_digest
from .contact_adjudication import contact_censoring_metadata, extract_harm_atoms, serialize_harm_atoms
from .contracts import _digest
from .ipc_protocol import make_packet_digest
from .overlay_v3 import _sign_receipt, _verify_signature
from .tree_promotion import (
    OVERLAY_PROTOCOL_V4_DIGEST, OVERLAY_PROTOCOL_V4_SPEC, classify_family_rescue_decomposition_v4,
    compute_overlay_retention_report, evaluate_inherited_harm_containment_v4,
)
from .tree_telemetry import paired_observed_horizon_burden_diagnostics


_SELECTION = OVERLAY_PROTOCOL_V4_SPEC["selection"]
ROSTER_V4 = _SELECTION["roster"]
_B, _M, _B5, _P, _V = ROSTER_V4
_PAIRS = {
    "native_to_emergency": (_B, _M), "native_to_candidate": (_B, _V),
    "emergency_to_candidate": (_M, _V), "native_to_b5": (_B, _B5),
    "parent_to_candidate": (_P, _V),
}
_INVALID, _STOP = "STOP_INVALID_PANEL", "STOP_NO_WINNER"
_HEADROOM, _PASS = "INCONCLUSIVE_PARENT_HEADROOM", "PASSED_SELECTION_V4"


def project_selection_manifest_v4(manifest, *, stage):
    """Pin a complete 1A or 1B assignment without renumbering any scenario."""
    doc = screen.read_document(manifest)
    if (stage not in _SELECTION["strata"] or doc.get("stage", stage) != stage
            or doc.get("eligible_for_promotion", True) is not True
            or doc.get("eligible_for_reselection", True) is not True
            or doc.get("schema") == "fresh-selection-v3/1"):
        raise ValueError("expected a prospective Stage 1A or 1B manifest")
    source = make_packet_digest({k: v for k, v in doc.items() if k != "sha256"})
    if doc.get("sha256", source) != source:
        raise ValueError("selection manifest digest mismatch")
    geometry = {r["corridor_uid"]: r for r in doc.get("corridors", ())}
    if len(geometry) != len(doc.get("corridors", ())):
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
        corridor_row = geometry.get(corridor, {})
        if ("corridors" in doc and corridor not in geometry
                or any(corridor_row[k] != s[k] for k in corridor_row.keys() & s.keys())):
            raise ValueError("unregistered or mismatched corridor geometry")
        roots[str(uid)] = deepcopy(dict(corridor_row, **s))
    strata = Counter(stratum for _, stratum in families.values())
    if (strata != _SELECTION["strata"][stage]
            or any(group != set(critical.MECHANISMS) for group in mechanisms.values())):
        raise ValueError("incomplete Stage 1 family, stratum or mechanism coverage")
    projection = dict(schema="stage-manifest-v4/1", stage=stage, source_sha256=source,
                      assignment_digest=canonical_digest(roots), family_count=len(families),
                      root_count=len(roots), cells_per_arm=len(roots) * len(_SELECTION["regimes"]))
    return dict(projection, stage_manifest_digest=canonical_digest(projection), roots=roots)


def build_overlay_registration_v4(selection_manifest, *, stage, selection_public_key, active_seals):
    """The two optional scientific comparators cannot replace an entrant."""
    projection = project_selection_manifest_v4(selection_manifest, stage=stage)
    optional = tuple(n for n in _SELECTION["optional_matched_comparators"] if n in active_seals)
    reg = dict(schema="overlay-registration-v4/1", protocol_version="v4",
               protocol_digest=OVERLAY_PROTOCOL_V4_DIGEST, stage=stage, automatic_stage3=False,
               roster=list(ROSTER_V4 + optional), active_seals=dict(active_seals),
               selection_public_key=selection_public_key, manifest_sha256=projection["source_sha256"],
               stage_manifest_digest=projection["stage_manifest_digest"])
    return validate_overlay_registration_v4(reg)


def validate_overlay_registration_v4(registration, selection_manifest=None):
    reg = deepcopy(screen.read_document(registration))
    fields = {"schema", "protocol_version", "protocol_digest", "stage", "automatic_stage3",
              "roster", "active_seals", "selection_public_key", "manifest_sha256", "stage_manifest_digest"}
    if (not isinstance(reg, dict) or set(reg) != fields or reg["schema"] != "overlay-registration-v4/1"
            or reg["protocol_version"] != "v4" or reg["protocol_digest"] != OVERLAY_PROTOCOL_V4_DIGEST
            or reg["stage"] not in _SELECTION["strata"] or reg["automatic_stage3"] is not False
            or not isinstance(reg["active_seals"], dict)):
        raise ValueError("invalid v4 registration")
    seals = reg["active_seals"]
    names = [*ROSTER_V4, *(n for n in _SELECTION["optional_matched_comparators"] if n in seals)]
    for digest in (*seals.values(), reg["manifest_sha256"], reg["stage_manifest_digest"],
                   reg["selection_public_key"]):
        _digest(digest)
    if (reg["roster"] != names or set(names) != seals.keys() or len(set(seals.values())) != len(names)
            or not ed25519_valid_public_key(bytes.fromhex(reg["selection_public_key"]))):
        raise ValueError("invalid v4 roster, seals or Ed25519 key")
    if selection_manifest is not None:
        projection = project_selection_manifest_v4(selection_manifest, stage=reg["stage"])
        _check_projection(reg, projection)
    return reg


def _check_projection(reg, projection):
    if (reg["manifest_sha256"] != projection["source_sha256"]
            or reg["stage_manifest_digest"] != projection["stage_manifest_digest"]):
        raise ValueError("unregistered v4 manifest projection")


def _arm_evidence(matrix, reg, name, row, root, regime):
    """Replay the existing worker seal and feedback before authorizing v4 endpoints."""
    run, metrics = row["run"], row["metrics"]
    arm = name if name in (_B, _M, _B5) else "HEGEL_TREE"
    if (row["status"] != "PASS" or row["arm"] != arm or row["regime"] != regime
            or row["timing"] != "exogenous" or type(row["root_id"]) is not int
            or row["root_id"] != root["root_id"] or row["mechanism"] != root["mechanism"]
            or canonical_digest({k: row["root"][k] for k in root}) != canonical_digest(root)
            or any(run[k] != root[k] for k in ("criticality_profile", "criticality_stratum"))
            or "probe" in row or "probe" in row["root"]
            or run["source_manifest_digest"] != reg["manifest_sha256"]
            or run["seed"] != matrix.fixtures.SEED + root["root_id"]
            or run["prehistory_s"] != root["criticality_profile"]["prehistory_s"]
            or any(type(metrics[k]) is not bool for k in ("legal", "script_executed"))
            or not metrics["script_executed"] or not row["attempt_uid"].strip()
            or run["follower_cohort"] != run["timeline"]["follower_cohort"]):
        raise ValueError("incomplete or mismatched v4 trajectory")
    matrix._reject_exhausted_retries(row)
    matrix._validate_retry_history(row, {})
    seal = matrix._recorded_seal(arm, run, row["seal"])
    if seal.digest() != reg["active_seals"][name]:
        raise ValueError("unregistered v4 arm seal")
    decisions = run["decisions"]
    matrix._trace(decisions, arm, run["prior_sha256"], run.get("tree_sha256"),
                  settings_digest=run.get("settings_digest"), wait_mode=run["config"].get("wait_mode", "full_wait"))
    observed = screen._clocked_row_v4(row)
    profile = observed[0]
    start, end = run["timeline"]["observation_start_frame"], decisions[-1]["applied_frame"]
    if observed[2] is not None:
        raise ValueError("missing applied gear")
    if (not 1 <= len(decisions) <= 310 or row["safe"] and len(decisions) < 157
            or not run["snapshots"] or run["snapshots"][-1]["frame"] != end
            or metrics["follower_tracking_ok"] != matrix._follower_tracking_ok(regime, run["timeline"])):
        raise ValueError("inconsistent v4 horizon or follower evidence")
    eligible = (profile.first_tick is not None and metrics["follower_tracking_ok"]
                and all(s.get("rescue_eligible", True) is True for s in (row, run, metrics)))
    evidence = dict(
        attempt_uid=row["attempt_uid"], safe=row["safe"], legal=metrics["legal"],
        rescue_eligible=eligible, timeout=metrics["timeout"], contact_profile=profile,
        censoring=contact_censoring_metadata(profile, last_applied_frame=end, observation_start_frame=start),
        trajectory_digest=make_packet_digest(row))
    return observed, evidence, seal.code_commit


def _collect(reg, projection, episodes):
    """Consume matched panels one episode at a time, including optional comparators."""
    matrix = screen._scripts().matrix
    expected = {f"{uid}/{r}/exogenous": (root, r) for uid, root in projection["roots"].items()
                for r in _SELECTION["regimes"]}
    ledger, commits, attempts = {}, {}, set()
    for episode, panel in episodes.items() if isinstance(episodes, Mapping) else episodes:
        if episode not in expected or episode in ledger or set(panel) != set(reg["roster"]):
            raise ValueError("missing, duplicate or unexpected v4 panel cell")
        root, regime = expected[episode]
        observed, arms = {}, {}
        for name, row in panel.items():
            obs, arm, commit = _arm_evidence(matrix, reg, name, row, root, regime)
            if arm["attempt_uid"] in attempts or commits.setdefault(name, commit) != commit:
                raise ValueError("duplicate attempt or changed executable")
            attempts.add(arm["attempt_uid"])
            observed[name], arms[name] = obs, arm
        identity = screen._scenario_identity_v4(panel[_B])
        if not identity or any(screen._scenario_identity_v4(r) != identity for r in panel.values()):
            raise ValueError("unmatched scenario or exogenous world")
        edges = {name: screen._reconstruct_validated_edge_v4(panel[a], panel[b], observed[a], observed[b])
                 for name, (a, b) in _PAIRS.items()}
        burden = (paired_observed_horizon_burden_diagnostics(panel[_B], panel[_V])
                  if regime in ("N", "R") else None)
        ledger[episode] = dict(family_uid=root["family_uid"], regime=regime, arms=arms,
                               edges=edges, burden=burden)
    if ledger.keys() != expected.keys():
        raise ValueError("incomplete v4 episode panel")
    return ledger, commits


def _family_rescues(ledger):
    e_rows = {key: row for key, row in ledger.items() if row["regime"] == "E"}
    return classify_family_rescue_decomposition_v4(e_rows, parent_arm=_P, candidate_arm=_V)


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


def _score(ledger):
    rescues = _family_rescues(ledger)
    invalid, lost, failed = [], [], []
    native, inherited, lower, incremental = set(), set(), set(), set()
    wins = {name: {"E": set(), "E_R": set()} for name in _PAIRS}
    costs = {"N": [], "R": []}
    illegal, uncertain = [], []
    edge_counts = {name: screen.count_evidence_classes_v4(row["edges"][name] for row in ledger.values())
                   for name in _PAIRS}
    for key, cell in sorted(ledger.items()):
        regime, arms, edges = cell["regime"], cell["arms"], cell["edges"]
        if arms[_P]["safe"] and not arms[_V]["safe"]:
            lost.append(key)
        if not arms[_V]["legal"]:
            illegal.append(key)
        if regime in costs:
            costs[regime].append(cell["burden"]["legacy_profile_burden"])

        def harms(left, right):
            a, b = arms[left], arms[right]
            return extract_harm_atoms(key, cell["family_uid"], regime, a["contact_profile"], b["contact_profile"],
                                      ref_safe=a["safe"], cand_safe=b["safe"])

        incr, direct, emergency = harms(_M, _V), harms(_B, _V), harms(_B, _M)
        incremental.update(incr)
        native.update(direct)
        inherited.update(emergency)
        if edges["native_to_emergency"].classification == "STRICT_CAUSAL":
            lower.update(emergency)
        elif direct & emergency:
            uncertain.append(key)
        for name, (left, right) in _PAIRS.items():
            edge = edges[name]
            if edge.classification == "UNRESOLVED":
                invalid.append([key, name])
            elif edge.classification == "COMMON_PRIMARY_ONLY" and right == _V and left in (_M, _B):
                # A common primary leaves later contacts and censoring intact.
                # Unknown follow-up cannot excuse an apparent secondary gain.
                if any(arms[n]["censoring"]["right_censored"] or
                       arms[n]["contact_profile"].all_roles - arms[n]["contact_profile"].primary_roles
                       for n in (left, right)):
                    uncertain.append(key)
            elif (regime in wins[name] and edge.rescue_credit_allowed
                  and arms[left]["rescue_eligible"] and arms[right]["safe"]
                  and (left != _B or edge.retention_credit_allowed)):
                wins[name][regime].add(key)

    containment = evaluate_inherited_harm_containment_v4(
        h_upper_candidate=frozenset(native), h_lower_reference=frozenset(lower),
        incremental_harm_verified=not edge_counts["emergency_to_candidate"]["UNRESOLVED"],
        secondary_uncertainty_can_flip=bool(uncertain or edge_counts["native_to_candidate"]["UNRESOLVED"]))
    if containment["status"] == "UNRESOLVED":
        invalid.append(["harm_containment", sorted(set(uncertain))])
    retention = compute_overlay_retention_report(
        denominator_ids_by_regime=wins["native_to_b5"], candidate_ids_by_regime=wins["native_to_candidate"],
        emergency_ids_by_regime=wins["native_to_emergency"])

    # The projected crossing has exactly four mechanisms per family and regime.
    def mean(values):
        return values[0] if min(values) == max(values) else fsum(values) / len(values)

    c_n, c_r = mean(costs["N"]), mean(costs["R"])
    net = {r: len(credited) - sum(cell["regime"] == r and cell["arms"][_M]["safe"]
                                 and not cell["arms"][_V]["safe"] for cell in ledger.values())
           for r, credited in wins["emergency_to_candidate"].items()}
    for name, veto in (("incremental_harm", incremental), ("extra_native_harm_atoms", containment["extra_atoms"]),
                       ("legality", illegal), ("lost_parent_safety", lost),
                       ("c_n", c_n > OVERLAY_PROTOCOL_V4_SPEC["burden"]["eps_n"]),
                       ("c_r", c_r > OVERLAY_PROTOCOL_V4_SPEC["burden"]["eps_r"])):
        if veto:
            failed.append(name)
    status = _stage1_status(invalid, failed, rescues)
    return dict(status=status, failed_gates=failed, invalid_evidence=invalid, **rescues,
                LostT1=len(lost), lost_parent_episodes=lost, illegal_episodes=illegal,
                c_n=c_n, c_r=c_r, direct_pair_couplings=edge_counts, direct_edge_count=len(ledger) * len(_PAIRS),
                net_verified_E=net["E"], net_verified_ER=net["E_R"],
                retention_report=retention.to_dict(), incremental_harm_atoms=serialize_harm_atoms(incremental),
                native_harm_atoms=serialize_harm_atoms(native), m_native_harm_atoms=serialize_harm_atoms(inherited),
                extra_native_harm_atoms=serialize_harm_atoms(containment["extra_atoms"]),
                inherited_harm_containment=containment["status"])


def adjudicate_stage1_v4(registration, selection_manifest, episodes):
    """Score episode ID -> registered arm name -> finalized raw matrix row."""
    reg = validate_overlay_registration_v4(registration)
    info = dict(schema="selection-report-v4/1", stage=reg["stage"], registration_digest=canonical_digest(reg),
                protocol_digest=OVERLAY_PROTOCOL_V4_DIGEST, stage_manifest_digest=reg["stage_manifest_digest"],
                automatic_stage3=False)
    try:
        projection = project_selection_manifest_v4(selection_manifest, stage=reg["stage"])
        _check_projection(reg, projection)
        ledger, commits = _collect(reg, projection, episodes)
        result = _score(ledger)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
        return dict(info, status=_INVALID, winner_name=None, invalid_evidence=[str(exc)], failed_gates=[],
                    **_family_rescues({}))
    for cell in ledger.values():
        cell["edges"] = {k: e.to_dict() for k, e in cell["edges"].items()}
        for arm in cell["arms"].values():
            arm["contact_profile"] = arm["contact_profile"].to_dict()
    return dict(info, **result, git_shas=commits, episodes=ledger,
                winner_name=_V if result["status"] == _PASS else None)


def evaluate_overlay_selection_v4(registration, selection_manifest, episodes, *, signing_key):
    """Sign every adjudication, including stops. Only a pass can become a lock."""
    reg = validate_overlay_registration_v4(registration)
    report = adjudicate_stage1_v4(reg, selection_manifest, episodes)
    _sign_receipt(reg, report, signing_key)
    report["selection_lock_digest"] = canonical_digest(report)
    return report


def validate_selection_report_v4(report, registration, *, selection_manifest, episodes, expected_lock_digest=None):
    """Verify the signature and replay original evidence independent of all supplied scores."""
    reg = validate_overlay_registration_v4(registration)
    row = dict(screen.read_document(report))
    digest = row.pop("selection_lock_digest", None)
    if canonical_digest(row) != digest or expected_lock_digest is not None and digest != expected_lock_digest:
        raise ValueError("selection report digest mismatch")
    _verify_signature(reg, row)
    row.pop("signature")
    expected = adjudicate_stage1_v4(reg, selection_manifest, episodes)
    if canonical_digest(expected) != canonical_digest(row):
        raise ValueError("v4 replay disagrees with signed adjudication")
    return dict(row, selection_lock_digest=digest)


def validate_selection_lock_v4(selection_lock, registration, *, selection_manifest, episodes, expected_lock_digest):
    _digest(expected_lock_digest)
    result = validate_selection_report_v4(selection_lock, registration, selection_manifest=selection_manifest,
                                          episodes=episodes, expected_lock_digest=expected_lock_digest)
    if result["status"] != _PASS:
        raise ValueError("failed selection cannot authorize a v4 lock")
    return result
