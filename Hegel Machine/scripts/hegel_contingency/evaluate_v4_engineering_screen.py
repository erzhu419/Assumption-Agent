"""Read-only V4 engineering screen or three-round Discover AULC comparison.

For standalone overlays pass --registration-json, --manifest-v2, --reference-shard
and --tree-support NAME=TREE:SUPPORT. Selection uses --stage selection_only,
--dual-dev-evidence-json and repeatable --candidate-shard NAME=PATH. For
--stage locked_confirmation pass --selection-lock-json, --expected-selection-lock-digest
and --confirmation-shard.

For native admission supply --discover-dir (the online loop output), --manifest-v2, --official-xmls,
--selection-shard and --confirmation-shard. Each exogenous matrix needs B0 and
HEGEL_TREE, plus B5 on Unopened Confirmation. Shards may be split across files.
An optional arm labelled parent must retain its HEGEL_TREE worker receipts
and match the Discover ledger's parent_seal_digest.
Supply --b0-emg-shard for both staged screens and any full screen whose
Discover admission used B0_emg. Locked confirmation requires a separate
--confirmation-b0-emg-shard after selection passes. The full screen also
accepts combined comparator files. Every emergency comparison requires clocked candidate and
B0_emg contacts in every cell and vetoes protected harms. Selection-only
takes no confirmation shards. Locked confirmation first replays selection for
the same frozen policy.
Alternatively use --compare-aulc-dirs DIR DIR ... to compare Discover ledgers.
"""
import argparse
from hashlib import sha256
import json
from math import inf, isfinite
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v4_online_hegel_loop as loop
from hegel_contingency import dev_manifest_v2, tree_promotion
from hegel_contingency.certification import REGIMES
from hegel_contingency.overlay_screen import (
    evaluate_overlay_selection_only, evaluate_locked_overlay_confirmation, evaluate_incremental_overlay_release,
    validate_overlay_registration, compute_runtime_dependency_digest, read_document,
    _direct_pairs, _pair_report, _overlay_report as _score_overlay, _invalid,
)
from hegel_contingency.continuation_bank import DevelopmentScope, _require_discover, eligible_family_digest
from hegel_contingency.firewall import assert_no_forbidden_eval_path
from hegel_contingency.tree_promotion import DevEpisodeOutcome, PromotionStatus

matrix = loop.matrix
ARM = loop.ARM
_STAGED_SEARCH = ("staged_search_v1", "repair_staged_v1")
_REJECTED_EMERGENCY_HARM = "REJECTED_EMERGENCY_HARM"


def _overlay_report(*args, **kwargs):
    return dict(_score_overlay(*args, **kwargs), authority="DIAGNOSTIC_ONLY_NOT_RELEASE_AUTHORITATIVE")


def _read(path, expected_sha=None):
    assert_no_forbidden_eval_path(path)
    raw = path.read_bytes()
    if expected_sha is not None and sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Discover digest mismatch for {path.name}")
    return matrix.decode_msg(raw)


def _discover_rounds(directory, ledger):
    """Read only the numbered files committed to by the Discover ledger."""
    records = ledger.get("rounds")
    if not isinstance(records, list) or not 1 <= len(records) <= 3:
        raise ValueError("invalid Discover rounds")
    for k, record in enumerate(records):
        path = directory / f"round_{k}.json"
        if (not isinstance(record, dict) or not record.get("sha256")
                or record.get("file") != path.name or record.get("round") != k):
            raise ValueError("inconsistent Discover round")
        row = _read(path, record["sha256"])
        if row.get("round") != k or not row.get("status") or record.get("status") != row["status"]:
            raise ValueError("inconsistent Discover round")
        if row.get("scope") != ledger.get("scope"):
            raise ValueError("inconsistent development scope in round")
        # Keep the historical F10 diagnostic shape after checking the file
        # digest. A failed comparison has no application event to serialize.
        for field in ("parent_coupling", "emergency_coupling", "incumbent_emergency_coupling"):
            pairs = row.get(field)
            if not isinstance(pairs, dict):
                continue
            for pair in pairs.values():
                if (isinstance(pair, dict) and pair.get("reason") == "POST_EMERGENCY_OUTCOME_EQUIVALENT"
                        and pair.get("diverged") is False and pair.get("coupled_through_divergence") is False
                        and pair.get("first_divergence_applied_frame") is None):
                    pair.pop("first_divergence_applied_frame", None)
        yield row


def _admission(directory, manifest):
    """Replay the last admission, including when later rounds kept the winner."""
    ledger = _read(directory / "ledger.json")
    if ledger.get("admitted_status") == PromotionStatus.REPAIR_ONLY:
        raise ValueError("REPAIR_ONLY cannot authorize engineering admission")
    for field in ("b0_seal_digest", "b5_seal_digest"):
        digest = ledger.get(field)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"missing or invalid Discover {field}")
    if (ledger["partition"] != "discover" or ledger["timing"] != "exogenous"
            or tuple(ledger["regimes"]) != loop.REGIMES
            or ledger["manifest_sha256"] != manifest["sha256"]
            or ledger["follower_cohort"] not in matrix.FOLLOWER_COHORTS
            or any(ledger["carla_versions"][k].split("-")[0] != "0.9.15" for k in ("client", "server"))):
        raise ValueError("invalid Discover ledger or manifest")
    winner = winner_index = None
    admitted_pairs = []
    for k, row in enumerate(_discover_rounds(directory, ledger)):
        if k == 0 and row.get("t0_qualification", {}).get("status") == PromotionStatus.QUALIFIED_T0:
            winner = dict(row, status=PromotionStatus.QUALIFIED_T0,
                          policy_digest=row["incumbent_policy_digest"],
                          candidate_sha256=row["parent_sha256"], tree_sha256=row["parent_sha256"],
                          support_sha256=row["parent_support_sha256"], promotion=row["t0_qualification"],
                          b0_emg=row.get("incumbent_b0_emg"), candidate=row["incumbent"])
            winner_index = 0
            if ledger.get("require_b0_emg") or row.get("incumbent_b0_emg") is not None:
                admitted_pairs.append(("B0_emg", row.get("incumbent_emergency_coupling")))
        if row["status"] == PromotionStatus.ADMITTED_FOR_DEV:
            admitted_pairs.append(("parent", row.get("parent_coupling")))
            if ledger.get("require_b0_emg") or row.get("b0_emg") is not None:
                admitted_pairs.append(("B0_emg", row.get("emergency_coupling")))
            winner, winner_index = row, k + 1
        elif k == 0 and row["status"] == PromotionStatus.QUALIFIED_T0:
            winner, winner_index = row, 0
            if ledger.get("require_b0_emg") or row.get("b0_emg") is not None:
                admitted_pairs.append(("B0_emg", row.get("emergency_coupling")))
    staged = ledger.get("search_mode") in _STAGED_SEARCH
    if (not winner or not winner.get("policy_digest") or not winner.get("support_sha256")
            or winner["candidate_sha256"] != winner["tree_sha256"]):
        raise ValueError("no seal-bound Discover admission for the frozen winner")
    if staged or "admitted_status" in ledger:
        if (ledger.get("admitted_status") != winner["status"] or ledger.get("admitted_round") != winner_index
                or ledger.get("admitted_policy_digest") != winner["policy_digest"]):
            raise ValueError("inconsistent frozen Discover admission")
    if ("parent_seal_digest" in ledger and "incumbent_policy_digest" in winner
            and ledger["parent_seal_digest"] != winner["incumbent_policy_digest"]):
        raise ValueError("parent PolicySeal disagrees with the admitted Discover round")

    version = ledger["library_version"]
    # A staged search can continue past its last formal admission. Bind the
    # held-out run to the snapshot identified by the verified admission row.
    index = winner_index if staged else len(ledger["rounds"])
    tree = _read(directory / f"T_{index}.json")
    support = _read(directory / f"leaf_support_{index}.json", winner["support_sha256"])
    compiled = loop.compile_tree(tree, library_version=version, allow_priority=False,
                                 upgrade_v2=version == "v3")
    if (compiled.tree_sha256 != winner["tree_sha256"]
            or not staged and (compiled.tree_sha256 != ledger["tree_sha256"]
                               or winner["support_sha256"] != ledger["leaf_support_sha256"])
            or support["tree_sha256"] != compiled.tree_sha256
            or support["compiled_bytecode_digest"] != compiled.compiled_bytecode_digest):
        raise ValueError("unbound Discover tree or support")
    if "admitted_status" in ledger and (
            ledger.get("admitted_tree") != tree or ledger.get("admitted_support") != support):
        raise ValueError("inconsistent frozen Discover admission")
    b0, parent, trial = ([DevEpisodeOutcome(**e) for e in winner[name]]
                         for name in ("b0", "incumbent", "candidate"))
    # Discover may use a subset of scenarios, always crossed with all four regimes.
    ids = {e.episode_id.split("/")[0] for e in b0}
    eligible = [r for r in matrix._partition_roots(manifest, "discover") if str(r["root_id"]) in ids]
    expected = {f"{r['root_id']}/{regime}/exogenous": (r["family_uid"], regime)
                for r in eligible for regime in loop.REGIMES}
    noncontact = set(winner["noncontact_failures"])
    if ({e.episode_id: (e.root_id, e.regime) for e in b0} != expected
            or noncontact.difference(e.episode_id for e in b0 if not e.safe)
            or noncontact.intersection(ledger["b5_rescue_ids"])):
        raise ValueError("invalid Discover panel or rescue eligibility")
    emergency = winner.get("b0_emg")
    if emergency is not None:
        emergency = [DevEpisodeOutcome(**e) for e in emergency]
    initial = winner["status"] == PromotionStatus.QUALIFIED_T0
    for reference, pairs in admitted_pairs:
        if not isinstance(pairs, dict) or pairs.keys() != expected.keys() or any(
                not isinstance(p, dict) or p.get("coupled_through_divergence") is not True
                or p.get("reason") not in ("applied_divergence", "no_divergence")
                for p in pairs.values()):
            raise ValueError(f"uncoupled Discover candidate and {reference}")
    scope = None if ledger.get("scope") is None else DevelopmentScope.from_dict(ledger["scope"])
    if scope and (scope.manifest_sha256 != ledger["manifest_sha256"]
                  or scope.eligible_family_digest != eligible_family_digest(eligible)
                  or scope.timing != ledger["timing"]
                  or set(scope.regime_set) != set(ledger["regimes"])):
        raise ValueError("inconsistent Discover development scope")
    entry = loop._dev_gate(parent, trial, b0, b5=ledger["b5_rescue_ids"],
                           noncontact_failures=noncontact, qualify_t0=initial, b0_emg=emergency,
                           scope=scope, require_b0_emg=ledger.get("require_b0_emg", False),
                           require_repair_clocks=ledger.get("search_mode") == "repair_staged_v1",
                           support_ok=loop._support_ok(tree, support, version), panel_complete=True)
    replay = loop._json(loop._ledger(entry))
    if scope is None and "scope" not in winner["promotion"]:
        replay.pop("scope", None)
    if "search_mode" not in ledger and all(e.contact_profile is None for e in b0 + parent + trial):
        # V4 comparison rows predate the primary and secondary harm breakdown.
        for name in ("vs_b0", "vs_parent", "vs_b0_emg"):
            recorded = winner["promotion"].get(name)
            if (isinstance(recorded, dict) and "primary_harms" not in recorded
                    and "secondary_harms" not in recorded and replay[name] is not None
                    and not replay[name]["primary_harms"] and not replay[name]["secondary_harms"]):
                del replay[name]["primary_harms"], replay[name]["secondary_harms"]
    if entry.status != winner["status"] or replay != winner["promotion"]:
        raise ValueError("Discover promotion does not replay")
    if staged:
        ledger = dict(ledger, admitted_tree_sha256=compiled.tree_sha256,
                      admitted_support_sha256=winner["support_sha256"])
    return ledger, entry, winner["policy_digest"]


class _PairFailure(ValueError):
    """A missing or uncoupled pair precludes scoring a partial panel."""


class _InconsistentOutcome(_PairFailure):
    """Retain the full-screen API's input error and expose the rejected report."""


_MIXED_SELECTION = "selection emergency shards must not contain confirmation rows"


def _check_selection_emergency_line(line):
    # Matrix JSONL writes plain partition tags. Reject absent or conflicting
    # tags before the JSON decoder materializes any held-out trajectory.
    if r"\u" in line:
        line = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), line)
    if set(re.findall(r'"partition"\s*:\s*"([^"]*)"', line)) != {"selection"}:
        raise ValueError(_MIXED_SELECTION)


def _partition(paths, manifest, partition, ledger, policy_digest, b0_emg_shards=None, *,
               pair_couplings=None, allow_mixed_emergency=False):
    selection = partition == "selection"
    roots = {str(r["root_id"]): r for r in matrix._partition_roots(manifest, partition)}
    if len(roots) != (16 if selection else 48):
        raise ValueError(f"wrong manifest size for {partition}")
    expected = {(rid, regime, "exogenous") for rid in roots
                for regime in (loop.REGIMES if selection else REGIMES)}
    staged = ledger.get("search_mode") in _STAGED_SEARCH
    tree_sha = ledger["admitted_tree_sha256" if staged else "tree_sha256"]
    support_sha = ledger["admitted_support_sha256" if staged else "leaf_support_sha256"]
    emergency = tuple(b0_emg_shards or ())
    execution_options = set()

    def rows(path):
        strict_selection = selection and not allow_mixed_emergency
        stream = (matrix.iter_jsonl(path, check_line=_check_selection_emergency_line)
                  if strict_selection else matrix.iter_jsonl(path))
        for row in stream:
            if path in emergency:
                source = row["root"]["partition"]
                if strict_selection and (source != partition or row.get("partition", source) != partition):
                    raise ValueError(_MIXED_SELECTION)
                if row["arm"] != "B0_emg" or source not in ("selection", "unopened_confirmation"):
                    raise ValueError("unexpected B0_emg comparator episode")
                if source != partition:
                    if not allow_mixed_emergency:
                        raise ValueError("confirmation emergency shards must not contain selection rows")
                    continue
            elif row["arm"] == "B0_emg":
                raise ValueError("B0_emg episodes require a dedicated comparator shard")
            yield row

    def verify(row):
        key = str(row["root_id"]), row["regime"], row["timing"]
        root = roots.get(key[0])
        if (row["status"] != "PASS" or key not in expected or row["root"] != root
                or row.get("partition", partition) != partition or "regimes" in row
                or row["mechanism"] != root["mechanism"] or row["arm"] not in ("B0", "B5", ARM, "B0_emg", "parent")):
            raise ValueError(f"failed or unexpected {partition} episode")
        run, seal, metrics = row["run"], row["seal"], row["metrics"]
        loop._verify_trajectory(root, run, metrics, partition, rescue_eligible=row.get("rescue_eligible"))
        if (run["source_manifest_digest"] != manifest["sha256"]
                or run["seed"] != matrix.fixtures.SEED + root["root_id"]
                or run["prehistory_s"] != root["prehistory_s"]
                or run["follower_cohort"] != ledger["follower_cohort"]
                or run["versions"] != ledger["carla_versions"] or seal["code_commit"] != ledger["code_commit"]
                or loop.canonical_digest(seal["sources"]) != ledger["sources_sha256"]):
            raise ValueError(f"unbound {partition} stack or scenario")
        if (metrics["script_executed"] is not True or metrics["follower_tracking_ok"] is not True
                or not matrix._follower_tracking_ok(row["regime"], run["timeline"], metrics)
                or row["safe"] != matrix._adjudicate(run, metrics, seal["settings"])):
            raise ValueError(f"unverified {partition} outcome")
        if row["arm"] in (ARM, "parent") and (
                run["authority_mode"] != "CALIBRATED_GUARD"
                or run["config"]["library_version"] != ledger["library_version"]
                or run["config"].get("wait_mode", "full_wait") != ledger.get("wait_mode", "full_wait")
                or row["arm"] == ARM and (run["tree_sha256"] != tree_sha or run["support_digest"] != support_sha)):
            raise ValueError(f"unbound {partition} tree or support")
        if emergency and row["arm"] in (ARM, "B0_emg"):
            config = run["config"]
            monitor = config.get("monitor_version", "legacy_v0")
            recovery = config.get("conditional_recovery", monitor == "predictive_v1")
            verifier = config.get("lane_verifier_version", "legacy")
            execution_options.add((monitor, recovery, verifier))
            if (len(execution_options) != 1 or config["library_version"] != ledger["library_version"]
                    or monitor != ledger.get("monitor_version", monitor)
                    or verifier != ledger.get("lane_verifier_version", verifier)
                    or recovery != ledger.get("conditional_recovery", recovery)):
                raise ValueError(f"unmatched {partition} B0_emg execution settings")

    panels, seals, _, failed = matrix._load_panels(
        [*paths, *emergency], on_row=verify, iter_rows=rows, retain_traces=True, engineering_screen=True,
        legacy_role_only=not staged and b0_emg_shards is None and ledger.get("library_version") in ("v1", "v2"))
    arms = {"B0", ARM}
    if b0_emg_shards is not None:
        arms.add("B0_emg")
    if not selection or "B5" in seals:
        arms.add("B5")
    if any("parent" in panel for panel in panels.values()):
        arms.add("parent")
    pairs = _direct_pairs(panels, expected, arms)
    if pair_couplings is not None:
        pair_couplings.update(pairs)
    if failed or any(r is None for rows in pairs.values() for r in rows.values()):
        raise _PairFailure(f"incomplete {partition} pairs")
    if set(panels) != expected or any(set(p) != arms for p in panels.values()):
        raise ValueError(f"unexpected {partition} pairs")
    if seals[ARM].digest() != policy_digest:
        raise ValueError(f"{partition} PolicySeal disagrees with Discover")
    for comparator in ("B0", "B5", "B0_emg", "parent"):
        field = comparator.lower() + "_seal_digest"
        if comparator == "B0_emg" and field not in ledger:
            continue
        if comparator in arms and seals[comparator].digest() != ledger.get(field):
            raise ValueError(f"{partition} {comparator} PolicySeal disagrees with Discover")
    for name, receipts in pairs.items():
        for episode, receipt in receipts.items():
            if not receipt.coupled_through_divergence:
                # Identical applied histories with contradictory outcomes are
                # invalid input, even before any policy comparison is scored.
                if receipt.reason == "outcome_mismatch":
                    raise _InconsistentOutcome(f"uncoupled {partition} {name} {episode}: inconsistent outcomes")
                raise _PairFailure(f"uncoupled {partition} {name} {episode}: {receipt.reason}")
    for (rid, regime, _), panel in panels.items():
        if regime in ("N", "R"):
            panel["B0"]["v_ref"] = matrix._root_physics(roots[rid])["ego_speed_mps"]
    return panels, seals


def _outcomes(panels, comparator="B0"):
    b0, b5, candidate = [], [], []
    for key, panel in sorted(panels.items()):
        base, trial = panel[comparator], panel[ARM]
        identity = loop._name(key), base["family_uid"], key[1]

        def clocks(row):
            receipt = row.get("coupling")
            if comparator != "B0" or receipt is None or getattr(base.get("contact_profile"), "first_tick", None) is None:
                return {}
            return dict(diverged=receipt.diverged, first_divergence_tick=receipt.first_divergence_tick,
                        first_divergence_applied_frame=receipt.first_divergence_applied_frame)

        b0.append(DevEpisodeOutcome(*identity, base["safe"], contact_profile=base.get("contact_profile"),
                                    rescue_eligible=base.get("rescue_eligible")))
        if comparator == "B0" and "B5" in panel:
            b5.append(DevEpisodeOutcome(*identity, panel["B5"]["safe"],
                                        contact_profile=panel["B5"].get("contact_profile"), **clocks(panel["B5"])))
        # Selection has no separate B0 argument at the screen boundary.
        harm = matrix._protected_harm(base, trial) or (base["safe"] and not trial["safe"])
        burden = 0.
        if comparator == "B0" and key[1] in ("N", "R"):
            burden = matrix.telemetry.compute_legacy_profile_burden(
                base["motion"], trial["motion"], v_ref=base.get("v_ref", matrix.fixtures.F08_EGO_SPEED))
        candidate.append(DevEpisodeOutcome(*identity, trial["safe"], protected_harm=harm, burden=burden,
                                           contact_profile=trial.get("contact_profile"), **clocks(trial)))
    return candidate, b0, b5


def _vs_emergency(panels, *, staged=False):
    for key, panel in panels.items():
        ref, trial = panel.get("B0_emg"), panel.get(ARM)
        if ref is None or trial is None:
            raise ValueError(f"missing B0_emg vs candidate {key}")
        if "trace" in ref or "trace" in trial:
            if not ref.get("trace") or not trial.get("trace"):
                raise ValueError(f"missing B0_emg vs candidate trace {key}")
            direct = matrix._couple(ref, trial.copy())
            if not direct.coupled_through_divergence:
                raise ValueError(f"uncoupled B0_emg vs candidate {key}: {direct.reason}")
    if any(panel[arm].get("contact_profile") is None
           for panel in panels.values() for arm in (ARM, "B0_emg")):
        kind = "staged" if staged else "full"
        raise ValueError(f"{kind} screen requires clocked contact_profile for all candidate and B0_emg episodes")
    candidate, emergency, _ = _outcomes(panels, "B0_emg")
    comparison = tree_promotion._compare(tree_promotion._index(emergency), tree_promotion._index(candidate))
    return loop._json(comparison)


def _stage_report(emergency, candidate, seals, digest):
    """Apply absolute, equally weighted family costs against B0 and both harm vetoes."""
    indexed = tree_promotion._index(candidate)
    c_n = tree_promotion._root_mean(indexed, lambda e: e.burden, "N")
    c_r = tree_promotion._root_mean(indexed, lambda e: e.burden, "R")
    failed = [name for name, bad in (
        ("b0_protected_harm", any(e.protected_harm for e in candidate)),
        ("b0_emg_protected_harm", emergency["protected_harms"]),
        ("c_n", c_n is None or c_n > .05),
        ("c_r", c_r is None or c_r > .05),
    ) if bad]
    return dict(policy_digest=digest, failed_gates=failed, c_n=c_n, c_r=c_r,
                b0_emg_seal_digest=seals["B0_emg"].digest(), vs_b0_emg=emergency)


def evaluate_selection_only(discover_dir, manifest_v2, official_xmls, selection_shards,
                            b0_emg_shards=None):
    """Screen an admitted policy without opening confirmation shards."""
    return _evaluate(discover_dir, manifest_v2, official_xmls, selection_shards,
                     None, b0_emg_shards, stage="selection_only")


def evaluate_locked_confirmation(discover_dir, manifest_v2, official_xmls, selection_shards,
                                 confirmation_shards, b0_emg_shards=None, *, confirmation_b0_emg_shards=None):
    """Require a passing selection replay before evaluating the identical sealed policy."""
    return _evaluate(discover_dir, manifest_v2, official_xmls, selection_shards,
                     confirmation_shards, b0_emg_shards, stage="locked_confirmation",
                     confirmation_b0_emg_shards=confirmation_b0_emg_shards)


def evaluate_screen(discover_dir, manifest_v2, official_xmls, selection_shards, confirmation_shards,
                    b0_emg_shards=None, *, require_b0_emg: bool = False, confirmation_b0_emg_shards=None):
    """Retain Discover's emergency comparator and veto protected harms in either partition."""
    return _evaluate(discover_dir, manifest_v2, official_xmls, selection_shards,
                     confirmation_shards, b0_emg_shards, stage="full", require_b0_emg=require_b0_emg,
                     confirmation_b0_emg_shards=confirmation_b0_emg_shards)


def _evaluate(discover_dir, manifest_v2, official_xmls, selection_shards,
              confirmation_shards, b0_emg_shards, *, stage, require_b0_emg=False, confirmation_b0_emg_shards=None):
    staged = stage != "full"
    combined = not staged and confirmation_b0_emg_shards is None
    if not combined or require_b0_emg or b0_emg_shards is not None:
        b0_emg_shards = tuple(b0_emg_shards or ())
        if not b0_emg_shards:
            raise ValueError("screening requires nonempty B0_emg shards")
    if staged and not selection_shards:
        raise ValueError("missing staged screen shards")
    manifest = dev_manifest_v2.load_manifest_v2(manifest_v2, official_xmls=official_xmls)
    ledger, entry, digest = _admission(discover_dir, manifest)
    if b0_emg_shards is None and (ledger.get("require_b0_emg") or getattr(entry, "emergency", None) is not None
                                  or getattr(entry, "vs_b0_emg", None) is not None):
        raise ValueError("screening requires nonempty B0_emg shards")
    if not tree_promotion.has_formal_admission(entry):
        return dict(stage=stage, status=PromotionStatus.REJECTED.value, failed_gates=["development_admission"])
    pairs = {"selection": {}}

    def rejected_pairs(error):
        audit = _pair_report(pairs)
        report = dict(audit, status=PromotionStatus.REJECTED.value, stage=stage, policy_digest=digest,
                      failed_gates=[k for k in ("missing_pairs", "uncoupled_pairs") if audit[k]])
        if stage == "full" and isinstance(error, _InconsistentOutcome):
            error.report = report
            raise error
        return report

    try:
        selection, seals = _partition(selection_shards, manifest, "selection", ledger, digest,
                                      b0_emg_shards, pair_couplings=pairs["selection"],
                                      allow_mixed_emergency=combined)
    except _PairFailure as exc:
        return rejected_pairs(exc)
    sel = _vs_emergency(selection, staged=staged) if b0_emg_shards is not None else None
    selected, _, _ = _outcomes(selection)
    overlays = {}
    if sel is not None and pairs["selection"]:
        overlays["selection"] = _overlay_report(selection, selected, pairs["selection"])
    if staged:
        initial = _stage_report(sel, selected, seals, digest)
        if entry.root_ids.intersection(e.root_id for e in selected):
            initial["failed_gates"].append("discover_overlap")
        initial.update(_pair_report(pairs), stage="selection_only", selection_cells=len(selection),
                       status=PromotionStatus.REJECTED.value if initial["failed_gates"] else "PASSED_SELECTION")
        if overlays:
            initial["standalone_overlay"] = overlays["selection"]
        if stage == "selection_only" or initial["failed_gates"]:
            return initial
        if not confirmation_shards:
            raise ValueError("missing staged screen shards")

    if combined:
        confirmation_b0_emg_shards = b0_emg_shards
    else:
        confirmation_b0_emg_shards = tuple(confirmation_b0_emg_shards or ())
        if not confirmation_b0_emg_shards:
            raise ValueError("confirmation requires nonempty separate B0_emg shards")
    pairs["confirmation"] = {}
    try:
        confirmation, frozen = _partition(confirmation_shards, manifest, "unopened_confirmation", ledger, digest,
                                          confirmation_b0_emg_shards, pair_couplings=pairs["confirmation"],
                                          allow_mixed_emergency=combined)
    except _PairFailure as exc:
        return rejected_pairs(exc)
    conf = _vs_emergency(confirmation, staged=staged) if b0_emg_shards is not None else None
    if any(frozen[arm] != seal for arm, seal in seals.items()):
        raise ValueError("mixed policy seals across partitions")
    confirmed, b0, b5 = _outcomes(confirmation)
    result = tree_promotion.evaluate_engineering_screen(
        entry, selected, confirmed, b0, b5, policy_digest=digest)
    report = dict(_pair_report(pairs), status=result.status.value, policy_digest=result.policy_digest,
                  selection_cells=len(selection), confirmation_cells=len(confirmation))
    if conf is not None and pairs["confirmation"]:
        overlays["confirmation"] = _overlay_report(confirmation, confirmed, pairs["confirmation"])
        report["standalone_overlay"] = overlays
    if stage == "locked_confirmation":
        report.update(_stage_report(conf, confirmed, frozen, digest),
                      stage=stage, selection=initial)
        if result.status == PromotionStatus.REJECTED:
            report["failed_gates"].append("engineering_screen")
        if report["failed_gates"]:
            report["status"] = PromotionStatus.REJECTED.value
    elif b0_emg_shards is not None:
        report.update(b0_emg_seal_digest=seals["B0_emg"].digest(),
                      selection_vs_b0_emg=sel, confirmation_vs_b0_emg=conf,
                      vs_b0_emg=dict(selection=sel, confirmation=conf))
        if sel["protected_harms"] or conf["protected_harms"]:
            report.update(status=_REJECTED_EMERGENCY_HARM, failed_gates=["b0_emg_protected_harm"])
            if result.status == PromotionStatus.REJECTED:
                report["failed_gates"].append("engineering_screen")
    return report


def matched_budget_aulc(curves):
    """Map each arm's four (cumulative rollouts, V_k) points to normalized areas."""
    if len(curves) < 2:
        raise ValueError("expected at least two arms")
    for points in curves.values():
        if (len(points) != 4 or points[0][0] != 0
                or any(type(b) not in (int, float) or not isfinite(b)
                       or type(v) not in (int, float) or not (isfinite(v) or v == -inf)
                       for b, v in points)
                or any(b <= a for (a, _), (b, _) in zip(points, points[1:]))):
            raise ValueError("expected K=3 scores on increasing rollout budgets from zero")
    common = min(points[-1][0] for points in curves.values())
    arms = {}
    for name, points in curves.items():
        full = tree_promotion.compute_aulc(points, normalize=True)
        matched = full  # A protected-harm veto invalidates the entire curve.
        if full != -inf and points[-1][0] > common:
            i = next(i for i, (b, _) in enumerate(points) if b >= common)
            left, v0 = points[i - 1]
            right, v1 = points[i]
            end = v1 if right == common else v0 + (v1 - v0) * (common - left) / (right - left)
            matched = tree_promotion.compute_aulc([*points[:i], (common, end)], normalize=True)
        arms[name] = dict(final_budget=points[-1][0], equal_k_aulc=full, matched_budget_aulc=matched)
    return dict(K=3, B_common=common, arms=arms)


def matched_physical_budget_aulc(curves, *, common_budget=None):
    """Integrate admitted score as a step function of cumulative physical rollouts.

    Native B0 contributes zero until the first admission. The last admitted
    policy is held through unused budget. Without an explicit budget, use the
    shortest observed horizon across arms.
    """
    if not curves:
        raise ValueError("expected at least one physical rollout curve")
    curves = {name: list(points) for name, points in curves.items()}
    if any(not points or type(points[-1][0]) not in (int, float) for points in curves.values()):
        raise ValueError("expected nonempty numeric physical rollout checkpoints")
    if common_budget is None:
        common_budget = min(points[-1][0] for points in curves.values())
    if type(common_budget) not in (int, float) or not isfinite(common_budget) or common_budget <= 0:
        raise ValueError("expected a positive finite common physical budget")
    arms = {}
    for name, points in curves.items():
        # Validate even checkpoints past the cutoff. Replays can have zero
        # additional physical cost, so successive budgets may coincide.
        end = points[-1][0]
        if end > common_budget:
            tree_promotion.compute_admitted_aulc(points)
            points = [(b, score) for b, score in points if b <= common_budget]
        area = tree_promotion.compute_admitted_aulc(points or [(0, 0.)], final_budget=common_budget)
        arms[name] = dict(final_budget=end, matched_physical_budget_aulc=area)
    return dict(B_common=common_budget, arms=arms)


def _verify_admitted_area(points, ledger, final_budget):
    area = tree_promotion.compute_admitted_aulc(points, final_budget=final_budget)
    score = ledger.get("AULC_admitted")
    if type(score) not in (float, int) or not isfinite(score) or abs(area - score) > 1e-12:
        raise ValueError("admitted area disagrees with checkpoint ledger")
    return area


def _verified_admitted_curve(directory, ledger):
    """Replay the native fallback, optional T0 qualification and each accepted edit."""
    points = ledger.get("admitted_curve")
    if not isinstance(points, list) or not points or points[0] != [0, 0.]:
        raise ValueError("admitted_curve must start at the native B0 fallback")
    expected, scores = [[0, 0.]], []
    admissions = [[0, 0.]]
    first = None
    budgets = ledger["cumulative_rollouts"]
    nonadmissions = {PromotionStatus.REJECTED, "NO_ADMISSIBLE_PROPOSAL"}
    if ledger.get("search_mode") == "staged_search_v1":
        nonadmissions.add(PromotionStatus.SEARCH_CANDIDATE)
    repair = ledger.get("search_mode") == "repair_staged_v1"
    if repair:
        nonadmissions.add(PromotionStatus.REPAIR_ONLY)
    for k, row in enumerate(_discover_rounds(directory, ledger)):
        budget = row.get("cumulative_rollouts")
        if type(budget) is not int or budget != budgets[k + 1] or row.get("V_k") != ledger["V_k"][k + 1]:
            raise ValueError("Discover round and rollout checkpoints disagree")
        if ("search_primary_curve" in row
                and row["search_primary_curve"] != ledger.get("search_primary_curve", [])[:k + 2]):
            raise ValueError("search checkpoints disagree with Discover round")
        if "physical_rollouts" in ledger:
            physical = ledger["physical_rollouts"][k + 1]
            charged = physical - ledger["physical_rollouts"][k]
            if (row.get("physical_rollouts", physical) != physical
                    or row.get("new_physical_rollouts", charged) != charged
                    or row.get("cache_saved_rollouts", budget - physical) != budget - physical
                    or row.get("budget_schema") != ledger.get("budget_schema")
                    or row.get("execution_mode") == "VERIFIED_STASIS_REPLAY"
                    and (charged or row["status"] != "NO_ADMISSIBLE_PROPOSAL")):
                raise ValueError("physical rollout checkpoints disagree with Discover round")
        if k == 0:
            qualification, cost = row.get("t0_qualification"), row.get("qualification_budget")
            if (not isinstance(qualification, dict) or type(cost) is not int or not 0 < cost <= budget
                    or qualification.get("status") not in (PromotionStatus.QUALIFIED_T0, PromotionStatus.REJECTED)
                    or qualification.get("safety_score") != ledger["V_k"][0]):
                raise ValueError("invalid Discover T0 qualification")
            if qualification["status"] == PromotionStatus.QUALIFIED_T0:
                expected.append([cost, qualification.get("S_balanced")])
                admissions.append(expected[-1])
                first = cost
            scores.append(expected[-1][1])
        if row["status"] == PromotionStatus.ADMITTED_FOR_DEV:
            promotion = row.get("promotion")
            if not isinstance(promotion, dict) or promotion.get("status") != row["status"]:
                raise ValueError("invalid Discover admission")
            expected.append([budget, promotion.get("S_balanced")])
            admissions.append(expected[-1])
            if first is None:
                first = budget
        elif row["status"] not in nonadmissions:
            raise ValueError("invalid Discover round status")
        elif not repair and budget > expected[-1][0]:
            expected.append([budget, expected[-1][1]])
        scores.append(expected[-1][1])
        if (row.get("S_balanced_k") != scores[-1] or row.get("first_full_admission_budget", first) != first
                or row.get("time_to_first_admission", first) != first):
            raise ValueError("inconsistent admitted score or time in Discover round")
        _verify_admitted_area(expected, row, budget)
    if (len(scores) != len(budgets) or points != expected or ledger.get("S_balanced_k") != scores
            or ledger.get("first_full_admission_budget", first) != first
            or "time_to_first_admission" not in ledger or ledger["time_to_first_admission"] != first):
        raise ValueError("admitted_curve or first admission disagrees with Discover rounds")
    if "physical_admitted_curve" in ledger:
        costs = dict(zip(budgets, ledger["physical_rollouts"], strict=True))
        if ledger["physical_admitted_curve"] != [[costs.get(b, b), s] for b, s in admissions]:
            raise ValueError("physical admissions disagree with formal admission checkpoints")
    return points, _verify_admitted_area(points, ledger, budgets[-1])


def _physical_horizon(ledger):
    logical, physical = ledger["cumulative_rollouts"], ledger["physical_rollouts"]
    horizon = ledger.get("physical_budget_horizon", logical[-1])
    if (not isinstance(physical, list) or len(physical) != len(logical) or physical[0] != 0
            or any(type(b) is not int for b in physical)
            or any(not 0 <= physical[i] - physical[i - 1] <= logical[i] - logical[i - 1]
                   for i in range(1, len(logical)))
            or type(horizon) is not int or horizon <= 0 or horizon < physical[-1]):
        raise ValueError("invalid physical rollout costs or horizon")
    saved = [b - p for b, p in zip(logical, physical)]
    if ledger.get("cache_saved_rollouts", saved) != saved:
        raise ValueError("inconsistent physical and saved rollout costs")
    return horizon


def _physical_curve(points, ledger):
    # T0 can qualify between checkpoints, before the first possible cache
    # hit. Its physical and logical costs are identical.
    costs = dict(zip(ledger["cumulative_rollouts"], ledger["physical_rollouts"]))
    curve = [(costs.get(b, b), score) for b, score in points]
    if "AULC_physical" in ledger:
        area = tree_promotion.compute_admitted_aulc(curve, final_budget=_physical_horizon(ledger))
        value = ledger["AULC_physical"]
        if type(value) not in (float, int) or not isfinite(value) or abs(area - value) > 1e-12:
            raise ValueError("physical area disagrees with checkpoint ledger")
    return curve


def _search_area(ledger):
    curve = [(b, -inf if score == "-inf" else score) for b, score in ledger["search_primary_curve"]]
    if [b for b, _ in curve] != ledger["cumulative_rollouts"]:
        raise ValueError("search checkpoints disagree with rollout costs")
    area = tree_promotion.compute_aulc(curve, normalize=True)
    if loop._json(area) != ledger["AULC_search_primary_v1"]:
        raise ValueError("search area disagrees with checkpoint ledger")
    return area


def compare_aulc_dirs(directories):
    curves, ledgers = {}, {}
    cohort = None
    fields = ("partition", "regimes", "timing", "manifest_sha256",
              "follower_cohort", "code_commit", "sources_sha256", "b0_b5_sha256",
              "monitor_version", "conditional_recovery")
    protocol = ("budget_schema", "guard_version", "wait_mode", "anchor_version", "proposal_version",
                "scope", "excluded_root_ids", "require_b0_emg", "lane_verifier_version", "include_lane_geometry",
                "no_rendering_rollout", "require_cached_triggers",
                "search_mode", "stasis_cache", "b0_emg_sha256", "b0_emg_seal_digest", "support_bank_sha256",
                "proposer_backend", "proposer_budget", "dry_run_replay", "orchestrator_sha256")
    for directory in directories:
        ledger = _read(directory / "ledger.json")
        criticality = ledger.get("partition") == "dev_criticality"
        root_ids = "dev_criticality_root_ids" if criticality else "discover_root_ids"
        if (any(not ledger.get(k) for k in fields if k != "conditional_recovery")
                or type(ledger.get("conditional_recovery")) is not bool
                or not isinstance(ledger.get(root_ids), list) or not ledger[root_ids]
                or ("discover_root_ids" if criticality else "dev_criticality_root_ids") in ledger):
            raise ValueError("incomplete development cohort or manifest")
        # Historical cohorts omit the newer fields. A field present in
        # just one arm cannot establish a matched protocol.
        identity = {k: ledger[k] for k in fields + (root_ids,) + protocol if k in ledger}
        scope = None if ledger.get("scope") is None else DevelopmentScope.from_dict(ledger["scope"])
        if scope and (scope.partition != ledger["partition"] or scope.manifest_sha256 != ledger["manifest_sha256"]
                      or scope.timing != ledger["timing"] or scope.regime_set != tuple(ledger["regimes"])):
            raise ValueError("inconsistent development cohort and scope")
        if cohort is None:
            cohort = identity
        elif cohort != identity:
            changed = sorted(k for k in cohort.keys() | identity.keys()
                             if k not in cohort or k not in identity or cohort[k] != identity[k])
            raise ValueError(f"mismatched Discover cohort or protocol ({', '.join(changed)})")
        _require_discover(ledger["partition"], scope, regimes=ledger["regimes"])
        arm = ledger["arm_name"]
        if arm in curves:
            raise ValueError("duplicate arm name")
        scores = [-inf if v == "-inf" else v for v in ledger["V_k"]]
        curves[arm] = list(zip(ledger["cumulative_rollouts"], scores, strict=True))
        ledgers[arm] = directory, ledger
    report = matched_budget_aulc(curves)
    common = report["B_common"]
    physical_curves = {}
    if any("physical_rollouts" in ledger for _, ledger in ledgers.values()):
        if not all("physical_rollouts" in ledger for _, ledger in ledgers.values()):
            raise ValueError("mismatched Discover physical budget semantics")
        # Match declared horizons. Early deterministic stasis holds the last
        # admitted score through the unused budget.
        report["B_common_physical"] = min(_physical_horizon(ledger) for _, ledger in ledgers.values())
    for arm, (directory, ledger) in ledgers.items():
        row = report["arms"][arm]
        row["AULC"] = row["equal_k_aulc"]
        points, area = _verified_admitted_curve(directory, ledger)
        row["AULC_admitted"] = area
        row["matched_budget_aulc_admitted"] = tree_promotion.compute_admitted_aulc(
            [(b, s) for b, s in points if b <= common] or [(0, 0.)], final_budget=common)
        if "physical_rollouts" in ledger:
            physical_curves[arm] = _physical_curve(points, ledger)
        if "AULC_search_primary_v1" in ledger:
            row["AULC_search_primary_v1"] = _search_area(ledger)
    if physical_curves:
        physical = matched_physical_budget_aulc(physical_curves, common_budget=report["B_common_physical"])
        for arm, row in physical["arms"].items():
            report["arms"][arm]["AULC_physical"] = row["matched_physical_budget_aulc"]
    return report


def _standalone_cli(args):
    from readjudicate_dev_overlays import _named_paths

    if (not args.manifest_v2 or not args.reference_shard or not args.tree_support
            or args.selection_shard or args.b0_emg_shard or args.confirmation_b0_emg_shard):
        raise ValueError("overlay screens require --manifest-v2, --reference-shard and --tree-support")
    options = dict(official_xmls=args.official_xmls, tree_and_support_paths=_named_paths(args.tree_support, support=True))
    if args.stage == "selection_only":
        if (not args.dual_dev_evidence_json or not args.candidate_shard or args.selection_lock_json
                or args.expected_selection_lock_digest or args.confirmation_shard):
            raise ValueError("selection requires only dual DEV evidence and three named candidate shard sets")
        candidates = _named_paths(args.candidate_shard)
        return evaluate_overlay_selection_only(args.registration_json, args.dual_dev_evidence_json, args.manifest_v2,
                                               args.reference_shard, candidates,
                                               sealed_audit_sink=args.sealed_audit_sink, **options)
    if (args.stage != "locked_confirmation" or not args.selection_lock_json or not args.confirmation_shard
            or args.dual_dev_evidence_json or args.candidate_shard or args.sealed_audit_sink):
        raise ValueError("locked confirmation requires only the selection lock and winner shards")
    lock = read_document(args.selection_lock_json)
    return evaluate_locked_overlay_confirmation(args.registration_json, lock.get("selection_lock", lock),
                                                args.manifest_v2, args.reference_shard,
                                                args.confirmation_shard,
                                                expected_lock_digest=args.expected_selection_lock_digest, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--discover-dir", type=Path)
    mode.add_argument("--registration-json", type=Path, help="standalone overlay registration")
    parser.add_argument("--dual-dev-evidence-json", type=Path)
    parser.add_argument("--sealed-audit-sink", type=Path, help="exclusive forensic ledger for invalid Selection")
    parser.add_argument("--reference-shard", type=Path, nargs="+", action="extend")
    parser.add_argument("--candidate-shard", metavar="NAME=PATH", action="append")
    parser.add_argument("--tree-support", metavar="NAME=TREE:SUPPORT", action="append")
    parser.add_argument("--selection-lock-json", type=Path)
    parser.add_argument("--expected-selection-lock-digest")
    mode.add_argument("--compare-aulc-dirs", type=Path, nargs="+")
    parser.add_argument("--stage", choices=("full", "selection_only", "locked_confirmation"),
                        default="full")
    parser.add_argument("--manifest-v2", type=Path)
    parser.add_argument("--official-xmls", type=Path, nargs=2)
    parser.add_argument("--selection-shard", type=Path, nargs="+")
    parser.add_argument("--confirmation-shard", type=Path, nargs="+")
    parser.add_argument("--b0-emg-shard", type=Path, nargs="+", default=None)
    parser.add_argument("--confirmation-b0-emg-shard", type=Path, nargs="+")
    parser.add_argument("--require-b0-emg", action="store_true")
    args = parser.parse_args(argv)
    inputs = args.manifest_v2, args.official_xmls, args.selection_shard, args.confirmation_shard
    try:
        if args.registration_json:
            report = _standalone_cli(args)
        elif any((args.dual_dev_evidence_json, args.reference_shard, args.candidate_shard, args.tree_support,
                  args.selection_lock_json, args.expected_selection_lock_digest, args.sealed_audit_sink)):
            parser.error("standalone overlay arguments require --registration-json")
        elif args.compare_aulc_dirs:
            if (any(inputs) or args.b0_emg_shard or args.confirmation_b0_emg_shard
                    or args.require_b0_emg or args.stage != "full"):
                parser.error("screen inputs cannot be used with --compare-aulc-dirs")
            report = compare_aulc_dirs(args.compare_aulc_dirs)
        elif args.stage == "selection_only":
            if not all(inputs[:3]) or args.confirmation_shard or args.confirmation_b0_emg_shard:
                parser.error("selection_only requires the manifest, both XMLs and only the selection partition")
            report = evaluate_selection_only(args.discover_dir, *inputs[:3], b0_emg_shards=args.b0_emg_shard)
        else:
            if not all(inputs):
                parser.error("screen requires the manifest, both XMLs and both partitions")
            options = dict(b0_emg_shards=args.b0_emg_shard, confirmation_b0_emg_shards=args.confirmation_b0_emg_shard)
            if args.stage == "locked_confirmation":
                report = evaluate_locked_confirmation(args.discover_dir, *inputs, **options)
            else:
                report = evaluate_screen(args.discover_dir, *inputs, require_b0_emg=args.require_b0_emg, **options)
    except _InconsistentOutcome as exc:
        report = exc.report
    except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        if not args.registration_json:
            parser.error(str(exc))
        report = _invalid(exc)
    # Preserve the original compact, native-only full-screen CLI schema.
    # The Python report and all dual-reference and rejected screens include the audit.
    if not args.b0_emg_shard and report.get("status") == PromotionStatus.PASSED_ENGINEERING_SCREEN:
        report.pop("direct_pair_couplings", None)
    print(json.dumps(loop._json(report), sort_keys=True, allow_nan=False))
    return int(report.get("status") in (PromotionStatus.REJECTED, _REJECTED_EMERGENCY_HARM)
               or str(report.get("status")).startswith("STOP_"))


if __name__ == "__main__":
    sys.exit(main())
