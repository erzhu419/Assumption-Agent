"""Signed empirical evaluation of the frozen V5 controller."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
import re
import sys
from types import MappingProxyType

from . import certification, overlay_screen as screen, overlay_v4 as v4, selection_v4
from .canonical import canonical_digest
from .contracts import _digest
from .ipc_protocol import decode_msg, encode_msg
from .overlay_v3 import _sign_receipt, _verify_signature
from .tree_promotion import OVERLAY_PROTOCOL_V4_4_DIGEST, OVERLAY_PROTOCOL_V4_4_SPEC


EMPIRICAL_EVAL_V1_VERSION = "empirical-overlay-evaluation/1"
EMPIRICAL_REG_V1_SCHEMA = "empirical-overlay-registration/1"
EMPIRICAL_STAGE_STATUSES = MappingProxyType({
    "selection": "PASSED_EMPIRICAL_SELECTION_V1",
    "replication": "PASSED_EMPIRICAL_REPLICATION_V1",
    "confirmation": "PASSED_EMPIRICAL_CONFIRMATION_V1",
})
EMPIRICAL_EVAL_V1_SPEC = MappingProxyType({
    "version": EMPIRICAL_EVAL_V1_VERSION,
    "candidate": "V5_full", "parent": "empty_v3_T1",
    "controller_edits_allowed": False,
    "formal_v44_release_authorized": False,
    "historical_v44_readiness": "FAILED",
    "statistical_release_certificate": False,
    "historical_v44_protocol_digest": OVERLAY_PROTOCOL_V4_4_DIGEST,
    "operating_point": MappingProxyType(dict(eps_n=.055, eps_r=.050, report_pass_50=True,
                                             report_full_horizon=True)),
    "report_original_v44_exposure": True,
    "report_post_followup_divergence": True,
    "stage_order": tuple(EMPIRICAL_STAGE_STATUSES),
    "selection_roster": ("B0", "B0_emg", "B5", "empty_v3_T1", "V5_full", "V4.2"),
    "descriptive_only": ("V4.2",),
    "downstream_roster": ("B0", "B0_emg", "B5", "V5_full"),
    "downstream_parent_comparison": "T1 omitted, LostT1 unmeasured",
    "hold_cert_cohort": True,
})
EMPIRICAL_EVAL_V1_DIGEST = canonical_digest(EMPIRICAL_EVAL_V1_SPEC)


# Registration and geometry bindings
_PARTITIONS = dict(zip(EMPIRICAL_EVAL_V1_SPEC["stage_order"], OVERLAY_PROTOCOL_V4_4_SPEC["ordered_stages"]))
# Canonical digests of the three signed Turn-18 packets, including their signatures.
_TURN18_DEV_DIGESTS = {
    "discover": "b303d9d625ab45e6e8305037a89efb14a23ee378a7cd33308a7c1c3ab0de43d3",
    "dev_criticality": "f7bb2b933e293848c9dea1ebbcc68af8ec0bb6b3ecb569ff9fe720cf9bc4dbd3",
    "dev_stress": "f892e87f9a4d50502af8fe7e83c4f6522f625e164e1dd388e5b3682d5ca42bc4",
}


def _geometry_v1(doc):
    """Project only the three authorized stages from the committed exclusion proof."""
    pins = OVERLAY_PROTOCOL_V4_4_SPEC["dev_registration_readiness"]
    if not isinstance(doc, dict) or doc.get("sha256") != pins["geometry_manifest_sha256"]:
        raise ValueError("unregistered empirical Stage 1B geometry")
    full = decode_msg(v4._verified_selection_bindings(encode_msg(doc)))
    families = {stage: full["root_families"][name] for stage, name in _PARTITIONS.items()}
    # Stress reorders a subset of Criticality. Include even its excluded DEV roots here.
    seen = {row["family_uid"] for key in ("dev_manifest_v2", "dev_criticality_v1")
            for row in doc["exclusion_sources"][key]["scenarios"]
            if row["partition"] in ("discover", "dev_criticality")}
    for assignment in families.values():
        if seen.intersection(assignment.values()):
            raise ValueError("overlapping empirical or DEV family UIDs")
        seen.update(assignment.values())
    downstream = {stage: full["downstream_cohort_pins"][name] for stage, name in _PARTITIONS.items()
                  if stage != "selection"}
    public = {k: full[k] for k in ("manifest_sha256", "geometry_manifest_digest", "stage_mode",
                                   "geometry_inventory_digest", "stage_manifest_digest",
                                   "excluded_family_uids_digest")}
    return dict(public, root_families=families, downstream_cohort_pins=downstream), full


def _empirical_stage_roots(reg, partition, manifest, **geometry):
    name = _stage(partition)
    # v4's geometry verifier expects the complete original exclusion projection.
    if partition == "selection":
        _, bindings = _geometry_v1(reg["selection_manifest"])
    else:
        bindings = dict(root_families={name: reg["root_families"][partition]},
                        downstream_cohort_pins={name: reg["downstream_cohort_pins"][partition]})
    return v4._stage_roots(dict(reg, **bindings), name, screen.read_document(manifest), **geometry)


def build_empirical_registration_v1(
    selection_manifest, *, signing_key, selection_public_key, active_seals, executable_commit,
    runtime_dependency_digest, native_backend_seal, follower_cohort, external_geometry_replay_receipt,
    stage="1B", tree_artifacts=None, historical_v44_dev_receipt_digests=None,
    downstream_cohort_pins=None, root_families=None, external_geometry_replay_digest=None,
):
    """Bind the prospective design independently of the failed v4/4 readiness decision."""
    doc = screen.read_document(selection_manifest)
    geometry, _ = _geometry_v1(doc)
    receipt = screen.read_document(external_geometry_replay_receipt)
    if not isinstance(receipt, dict) or not receipt.get("sha256"):
        raise ValueError("missing Stage 1B geometry replay receipt")
    if v4._matched_roster(OVERLAY_PROTOCOL_V4_4_SPEC, active_seals) != EMPIRICAL_EVAL_V1_SPEC["selection_roster"]:
        raise ValueError("expected the six registered empirical roles")
    seals = dict(active_seals)
    backend = dict(native_backend_seal)
    backend.setdefault("shared_object_sha256", backend.get("compiled_binary_sha256"))
    contract = dict(EMPIRICAL_EVAL_V1_SPEC, operating_point=dict(EMPIRICAL_EVAL_V1_SPEC["operating_point"]))
    reg = dict(schema=EMPIRICAL_REG_V1_SCHEMA, protocol_version=EMPIRICAL_EVAL_V1_VERSION,
               protocol_digest=EMPIRICAL_EVAL_V1_DIGEST, contract=contract, stage=stage,
               roster=list(contract["selection_roster"]), candidate=contract["candidate"], parent=contract["parent"],
               active_seals=seals, selection_public_key=selection_public_key, follower_cohort=follower_cohort,
               executable_commit=executable_commit, runtime_dependency_digest=runtime_dependency_digest,
               native_backend_seal=backend, tree_artifacts=OVERLAY_PROTOCOL_V4_4_SPEC["frozen_workers"]["tree_artifacts"],
               historical_v44_readiness="FAILED", historical_v44_dev_receipt_digests=_TURN18_DEV_DIGESTS,
               selection_manifest=doc, external_geometry_replay_receipt=receipt,
               external_geometry_replay_digest=receipt["sha256"],
               geometry_evidence_bundle=selection_v4.geometry_evidence_bundle_v4(receipt),
               **v4._policy_pins(seals, contract["candidate"]), **geometry)
    for key, value in (("tree_artifacts", tree_artifacts), ("root_families", root_families),
                       ("downstream_cohort_pins", downstream_cohort_pins),
                       ("external_geometry_replay_digest", external_geometry_replay_digest),
                       ("historical_v44_dev_receipt_digests", historical_v44_dev_receipt_digests)):
        if value is not None and value != reg[key]:
            raise ValueError("unregistered empirical " + key)
    reg = deepcopy(reg)
    _sign_receipt(reg, reg, signing_key)
    return validate_empirical_registration_v1(reg)


def validate_empirical_registration_v1(reg, *, expected_public_key=None):
    reg = screen.read_document(reg)
    if not isinstance(reg, dict) or reg.get("schema") != EMPIRICAL_REG_V1_SCHEMA:
        raise ValueError("invalid empirical registration")
    _digest(reg.get("selection_public_key"))
    if expected_public_key is not None and reg["selection_public_key"] != expected_public_key:
        raise ValueError("untrusted empirical registration public key")
    _verify_signature(reg, reg)
    spec = EMPIRICAL_EVAL_V1_SPEC
    if (reg.get("protocol_version") != EMPIRICAL_EVAL_V1_VERSION or reg.get("stage") != "1B"
            or reg.get("protocol_digest") != EMPIRICAL_EVAL_V1_DIGEST
            or canonical_digest(reg.get("contract")) != EMPIRICAL_EVAL_V1_DIGEST
            or reg.get("historical_v44_readiness") != "FAILED"
            or reg.get("historical_v44_dev_receipt_digests") != _TURN18_DEV_DIGESTS
            or reg.get("candidate") != spec["candidate"] or reg.get("parent") != spec["parent"]
            or reg.get("roster") != list(spec["selection_roster"])
            or reg.get("follower_cohort") not in screen._scripts().matrix.FOLLOWER_COHORTS
            or not isinstance(reg.get("executable_commit"), str)
            or not re.fullmatch("[0-9a-f]{40}", reg["executable_commit"])):
        raise ValueError("invalid empirical design or historical bindings")
    _digest(reg.get("runtime_dependency_digest"))
    v4._verify_backend_v4(reg)
    v4._tree_artifacts(reg)
    seals = reg.get("active_seals")
    if (v4._matched_roster(OVERLAY_PROTOCOL_V4_4_SPEC, seals) != spec["selection_roster"]
            or any(reg.get(k) != v for k, v in v4._policy_pins(seals, spec["candidate"]).items())):
        raise ValueError("invalid empirical policy seals")
    projected, full = _geometry_v1(reg.get("selection_manifest"))
    proof = OVERLAY_PROTOCOL_V4_4_SPEC["dev_registration_readiness"]["geometry_commitment_sha256"]
    if (any(reg.get(k) != v for k, v in projected.items())
            or reg.get("geometry_evidence_bundle", {}).get("sha256") != proof):
        raise ValueError("mismatched empirical geometry or family assignment")
    certification.verify_geometry_replay_v4(dict(reg, **full), selection_manifest=reg["selection_manifest"])
    return reg


def _stage(partition):
    if partition not in _PARTITIONS:
        raise ValueError("unauthorized empirical partition (certification is sealed)")
    return _PARTITIONS[partition]


def _post_followup_diagnostics(ledger):
    """Common-primary /4 receipts record the first mismatch as a coupling failure.

    Use the original command clock, even with a delayed FIFO. A late applied
    effect alone cannot establish identical controls through the window.
    """
    identical, late = {}, []
    for episode, cell in sorted(ledger.items()):
        edge = cell["edges"]["emergency_to_candidate"]
        proof = edge.strict_receipt
        after = False
        if (edge.classification == "COMMON_PRIMARY_ONLY" and proof["prefix_verified"]
                and proof["verified_post_primary_policy_divergence"]):
            end = edge.common_primary_tick + 40
            after = (proof["selection_tick"] > end and edge.first_mismatch_tick > end
                     and edge.prefix_end_applied_frame > end)
            if after:
                late.append(episode)
        identical[episode] = edge.classification == "STRICT_CAUSAL" or after
    return dict(prefix_identical_through_c40=identical, post_followup_policy_divergence_episodes=late)


def _score_empirical(partition, ledger, roster, metadata, inventory, journal):
    stage = _stage(partition)
    version = OVERLAY_PROTOCOL_V4_4_SPEC["version"]
    # The prospective /4 score already implements dual-family selection,
    # Option B, net E, and both operating points. Only certification gates on
    # exposure. Keep its original diagnostics, including every failed family.
    score = v4._score(ledger, stage, protocol_version=version)
    panel = v4.diagnose_final_panel_compatibility_v4_4(ledger, roster=roster)
    for field in ("right_censored_harm_ambiguity", "binding_legality_failures", "benign_failures",
                  "out_of_horizon_edges", "unverified_follower_tracking", "trajectory_evidence_incomplete"):
        score[field] = panel[field]
    for issue in panel["invalid_evidence"]:
        if issue not in score["invalid_evidence"]:
            score["invalid_evidence"].append(issue)
    for field in ("binding_legality_failures", "benign_failures"):
        if score[field]:
            score["failed_gates"].append(field)
    if not metadata["parent_arm_included"]:
        del score["LostT1"], score["lost_parent_episodes"]
    if journal is not None:
        try:
            screen._scripts().matrix._audit_cumulative_journal_v1(
                journal, metadata["acquisition_registration_digest"], stage, inventory)
        except v4._ERRORS as exc:
            # Retain full exposure and safety disclosures on an invalid journal.
            score["invalid_evidence"].append(["cumulative_journal", str(exc)])
    score.update(post_followup_diagnostics=_post_followup_diagnostics(ledger),
                 incremental_B_pass=score["retention_report"]["incremental_B_pass"],
                 incH=len(score["incremental_harm_atoms"]), extH=len(score["extra_native_harm_atoms"]))
    if score["invalid_evidence"] or score["out_of_horizon_edges"] or score["unresolved_binding_edges"]:
        score["status"] = "STOP_INVALID_PANEL"
    elif score["failed_gates"]:
        score["status"] = "STOP_NO_WINNER"
    elif score["status"] == v4._passed(stage, version):
        score["status"] = EMPIRICAL_STAGE_STATUSES[partition]
    return score


def _metadata(reg, partition, ancestry, acquisition):
    roster = v4._roster(acquisition, _stage(partition))
    source = (reg["geometry_manifest_digest"] if partition == "selection"
              else reg["downstream_cohort_pins"][partition])
    return dict(schema="empirical-overlay-stage-receipt/1", protocol_version=EMPIRICAL_EVAL_V1_VERSION,
                protocol_digest=EMPIRICAL_EVAL_V1_DIGEST, registration_digest=acquisition["empirical_registration_digest"],
                acquisition_registration_digest=canonical_digest(acquisition), partition=partition,
                ancestor_receipt_digests=dict(ancestry), manifest_sha256=source,
                parent_arm_included=partition == "selection",
                candidate=reg["candidate"], parent=reg["parent"], tree_artifacts=reg["tree_artifacts"],
                follower_cohort=reg["follower_cohort"], policy_seals={n: reg["active_seals"][n] for n in roster},
                formal_v44_release_authorized=False, statistical_release_certificate=False)


def _invalid_panel(reason):
    # Missing trajectories cannot supply a denominator for any measurement.
    return dict(status="STOP_INVALID_PANEL", panel_error=reason, **v4._burden_thresholds(),
                c_n=None, c_r=None, c_n_full_horizon=None, c_r_full_horizon=None)


def _verify_stage(reg, partition, receipt, ancestry):
    """Replay a single signed stage with the verified digests of all earlier stages."""
    stage = _stage(partition)
    _verify_signature(reg, receipt)
    acquisition = screen._scripts().matrix._empirical_acquisition_v44(reg)
    metadata = _metadata(reg, partition, ancestry, acquisition)
    if any(receipt.get(k) != v for k, v in metadata.items()):
        raise ValueError("empirical receipt registration, stage or ancestor mismatch")
    if "panel_error" in receipt:
        reason = receipt["panel_error"]
        if not isinstance(reason, str) or not reason:
            raise ValueError("missing invalid panel reason")
        expected = _invalid_panel(reason)
    else:
        # Only the input to the historical compact replayer uses /4 wire
        # identity. The signed packet and its ancestor digests stay empirical.
        version = acquisition["protocol_version"]
        compact = dict(receipt, partition=stage, schema=v4._receipt_schema(stage, version),
                       protocol_version=version, protocol_digest=OVERLAY_PROTOCOL_V4_4_DIGEST,
                       registration_digest=metadata["acquisition_registration_digest"],
                       adjudicator_version=OVERLAY_PROTOCOL_V4_4_SPEC["adjudicator_version"])
        families = reg["root_families"][partition]
        limits = v4._compact_limits_v43(acquisition, stage, families)
        roster = v4._roster(acquisition, stage)
        ledger = v4._replay_ledger(compact, stage, families, roster, limits)
        expected = _score_empirical(partition, ledger, roster, metadata, receipt["attempt_inventory"],
                                    receipt["cumulative_journal"])
        metadata.update({k: receipt[k] for k in ("episodes", "attempt_inventory", "attempt_inventory_digest",
                                                "cumulative_journal")})
    if (set(receipt) != set(metadata) | set(expected) | {"signature"}
            or canonical_digest({k: receipt[k] for k in expected}) != canonical_digest(expected)):
        raise ValueError("contradictory empirical receipt or score")
    return receipt["status"] == EMPIRICAL_STAGE_STATUSES[partition]


def _verify_ancestors(reg, partition, ancestor_receipts):
    _stage(partition)
    order = EMPIRICAL_EVAL_V1_SPEC["stage_order"]
    required = order[:order.index(partition)]
    receipts = {} if ancestor_receipts is None else ancestor_receipts
    if not isinstance(receipts, Mapping) or receipts.keys() != set(required):
        raise ValueError("missing or unexpected empirical ancestor")
    ancestry = {}
    for name in required:
        receipt = screen.read_document(receipts[name])
        if not _verify_stage(reg, name, receipt, ancestry):
            raise ValueError("empirical ancestor did not pass: " + name)
        ancestry[name] = canonical_digest(receipt)
    return ancestry


def evaluate_empirical_stage_v1(partition, reg, manifest, episodes, *, signing_key,
                                ancestor_receipts=None, attempt_manifest=None, cumulative_journal=None):
    """Adjudicate complete /4 trajectories under the signed empirical contract."""
    stage = _stage(partition)
    reg = validate_empirical_registration_v1(reg)
    ancestry = _verify_ancestors(reg, partition, ancestor_receipts)
    v4._check_runtime(reg)
    matrix = screen._scripts().matrix
    acquisition = matrix._empirical_acquisition_v44(reg)
    report = _metadata(reg, partition, ancestry, acquisition)
    try:
        roots = _empirical_stage_roots(reg, partition, manifest)
        ledger, _, history = v4._collect(acquisition, stage, roots, episodes, attempt_manifest=attempt_manifest)
        if isinstance(cumulative_journal, (str, Path)):
            cumulative_journal = matrix.iter_jsonl(cumulative_journal)
        journal = None if cumulative_journal is None else list(cumulative_journal)
        score = _score_empirical(partition, ledger, v4._roster(acquisition, stage), report,
                                 history["attempt_inventory"], journal)
        report.update(**score, **history, episodes=v4._serialize(ledger), cumulative_journal=journal)
    except v4._ERRORS as exc:
        report.update(_invalid_panel(str(exc) or type(exc).__name__))
    if canonical_digest(reg) != report["registration_digest"]:
        raise ValueError("registration changed during empirical collection")
    _sign_receipt(reg, report, signing_key)
    return report


def verify_empirical_stage_receipt_v1(reg, partition, receipt, *, ancestor_receipts=None):
    """Return a substantive verdict only after independent signed compact replay."""
    _stage(partition)
    try:
        reg = validate_empirical_registration_v1(reg)
        ancestry = _verify_ancestors(reg, partition, ancestor_receipts)
        receipt = screen.read_document(receipt)
        passed = _verify_stage(reg, partition, receipt, ancestry)
        return passed, dict(partition=partition, status=receipt["status"], receipt_digest=canonical_digest(receipt),
                            registration_digest=receipt["registration_digest"])
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed empirical receipt or registration") from exc


def run_empirical_batch_v1(reg, stage_executor, *, stages=("selection", "replication", "confirmation")):
    """Authorize only an ordered prefix of the Blind Core ladder.

    The executor owns the key. The summary indexes the signed stage receipts
    by digest and never acts as an authorization for a subsequent run.
    """
    summary = dict(schema="empirical-overlay-batch/1", status="ERROR", completed_stages=[],
                   receipt_digests={}, stopped_at=None)
    ancestors = {}
    try:
        stages = tuple(stages)
        if not stages or stages != EMPIRICAL_EVAL_V1_SPEC["stage_order"][:len(stages)]:
            raise ValueError("expected an ordered empirical batch starting at selection")
        reg = screen.read_document(reg)
        summary["registration_digest"] = canonical_digest(reg)
        for stage in stages:
            summary["stopped_at"] = stage
            validate_empirical_registration_v1(reg)
            if _verify_ancestors(reg, stage, ancestors) != summary["receipt_digests"]:
                raise ValueError("changed batch ancestors")
            receipt = screen.read_document(stage_executor(stage, reg, dict(ancestors)))
            if canonical_digest(reg) != summary["registration_digest"]:
                raise ValueError("executor changed batch registration")
            passed, details = verify_empirical_stage_receipt_v1(reg, stage, receipt, ancestor_receipts=ancestors)
            if receipt["ancestor_receipt_digests"] != summary["receipt_digests"]:
                raise ValueError("executor changed batch ancestors")
            summary["receipt_digests"][stage] = details["receipt_digest"]
            summary["status"] = receipt["status"]
            if passed is not True or receipt["status"] != EMPIRICAL_STAGE_STATUSES[stage]:
                return summary
            ancestors[stage] = receipt
            summary["completed_stages"].append(stage)
        summary["stopped_at"] = None
    except Exception as exc:
        summary.update(status="ERROR", error=str(exc) or type(exc).__name__)
    return summary


def _matrix_stage(partition):
    for name, stage in _PARTITIONS.items():
        if partition == stage:
            return name
    raise ValueError("empirical evaluation keeps certification sealed")


def _matrix_ancestors(selection_lock, replication_report):
    return {name: screen.read_document(value) for name, value in
            (("selection", selection_lock), ("replication", replication_report)) if value is not None}


def preflight_empirical_matrix_v1(partition, *, registration, selection_lock=None, expected_lock_digest=None,
                                  replication_report=None, confirmation_report=None, manifest=None,
                                  follower_cohort=None, **geometry):
    """Worker preflight runs before the launcher opens the prospective manifest."""
    name = _matrix_stage(partition)
    reg = validate_empirical_registration_v1(registration)
    if confirmation_report is not None or follower_cohort not in (None, reg["follower_cohort"]):
        raise ValueError("wrong empirical stage or follower cohort")
    v4._check_runtime(reg)
    ancestors = _matrix_ancestors(selection_lock, replication_report)
    pins = _verify_ancestors(reg, name, ancestors)
    if pins.get("selection") != expected_lock_digest:
        raise ValueError("wrong empirical selection lock digest")
    if manifest is not None:
        _empirical_stage_roots(reg, name, manifest, **geometry)
    return reg


def evaluate_empirical_matrix_v1(partition, manifest, episodes, *, registration, selection_lock, replication_report,
                                 expected_lock_digest, confirmation_report, signing_key, attempt_manifest,
                                 cumulative_journal, **geometry):
    """Bridge the matrix CLI's registered stage names and external geometry options."""
    name = _matrix_stage(partition)
    if any(geometry.values()):
        _empirical_stage_roots(registration, name, manifest, **geometry)
    ancestors = _matrix_ancestors(selection_lock, replication_report)
    if confirmation_report is not None or (canonical_digest(ancestors["selection"]) if "selection" in ancestors
                                           else None) != expected_lock_digest:
        raise ValueError("wrong empirical stage or selection lock digest")
    return evaluate_empirical_stage_v1(name, registration, manifest, episodes, signing_key=signing_key,
                                       ancestor_receipts=ancestors, attempt_manifest=attempt_manifest,
                                       cumulative_journal=cumulative_journal)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    verify = parser.add_subparsers(required=True).add_parser("verify-receipt")
    verify.add_argument("--registration", required=True, type=Path)
    verify.add_argument("--partition", required=True, choices=tuple(_PARTITIONS))
    verify.add_argument("--receipt", required=True, type=Path)
    verify.add_argument("--ancestor", action="append", default=[], type=Path)
    args = parser.parse_args(argv)
    try:
        ancestors = {}
        for path in args.ancestor:
            receipt = screen.read_document(path)
            name = receipt["partition"]
            if name in ancestors:
                raise ValueError("duplicate ancestor")
            ancestors[name] = receipt
        passed, details = verify_empirical_stage_receipt_v1(args.registration, args.partition, args.receipt,
                                                             ancestor_receipts=ancestors)
        sys.stdout.write(encode_msg(details))
        return 0 if passed else 42
    except Exception as exc:
        print(f"Empirical receipt verification failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
