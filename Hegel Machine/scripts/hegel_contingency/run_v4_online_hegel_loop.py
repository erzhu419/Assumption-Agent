"""Run at most three development rounds on a fixed, exogenous E/N/R/E_R panel.

Use --roots as in run_carla_dev12_matrix.py (indices within the training partition).
Supply immutable B0/B5 shards, optionally covering a superset of these indices.
DEV-Criticality requires B0_emg, either combined or separate. Each new tree
gets a developmental probe or offline PASS-bank fit and a guarded rollout for scoring.

--dry-run-replay [DIR] reads saved matrix JSONL files instead of calling CARLA.
DIR defaults to the B0/B5 shard's directory. Expected stems are T_0_probe,
incumbent_K, continuations_K, candidate_K_probe and candidate_K (K starts at
zero, omit unused stages). Use a fresh --out-dir. Replay still checks manifest,
receipts, fitted support, branch prefixes and outcomes. No Codex calls in replay.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, is_dataclass, replace
from enum import Enum
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import run_carla_dev12_matrix as matrix
from hegel_contingency import continuation_bank as bank, dev_criticality_v1, dev_manifest_v2, tree_guard
from hegel_contingency import tree_promotion, tree_proposer, tree_revision, tree_runtime
from hegel_contingency.contact_adjudication import ContactProfile, compare_contact_profiles, extract_contact_profile
from hegel_contingency.firewall import assert_no_forbidden_eval_path, assert_official_xml_path
from hegel_contingency.receipts import EpisodeCouplingOutcome, canonical_digest
from hegel_contingency.tree_compile import compile_tree
from hegel_contingency.tree_schema import EMPTY_TREE, parse, tree_digest

REGIMES = bank.DISCOVER_REGIMES
DIMENSIONS = matrix.ANCHOR_DIMENSIONS
_entry_anchors = matrix._entry_anchors
choose_anchor_causal = matrix.choose_anchor_causal
ANCHOR_MEASUREMENT_FLOOR = (250.0 ** 2, 250.0 ** 2)
ARM = "HEGEL_TREE"
BUDGET_SCHEMA = "logical-and-physical/1"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("init-tree-json", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    designs = parser.add_mutually_exclusive_group(required=True)
    designs.add_argument("--manifest-v2", type=Path)
    designs.add_argument("--manifest-criticality-v1", type=Path)
    parser.add_argument("--partition", choices=("discover", "dev_criticality"), default="discover")
    refs = parser.add_mutually_exclusive_group(required=True)
    refs.add_argument("--b0-b5-shard", type=Path, help="B0+B5, optionally with B0_emg")
    refs.add_argument("--b0-shards", type=Path, nargs="+")
    parser.add_argument("--b5-shards", type=Path, nargs="+")
    parser.add_argument("--require-b0-emg", action="store_true")
    parser.add_argument("--official-xmls", type=Path, nargs="+", required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--experiment-id", help="shared experiment name across matched arms")
    parser.add_argument("--library-version", choices=("v1", "v2", "v3"), default="v2")
    parser.add_argument("--corridor-triggers-cache", type=Path)
    parser.add_argument("--require-cached-triggers", action="store_true")
    parser.add_argument("--no-rendering-rollout", action="store_true")
    parser.add_argument("--lane-verifier-version", choices=("legacy", "actual_v1"))
    parser.add_argument("--include-lane-geometry", action="store_true")
    parser.add_argument("--monitor-version", choices=("legacy_v0", "predictive_v1"), default="predictive_v1")
    parser.add_argument("--conditional-recovery", action=argparse.BooleanOptionalAction)
    parser.add_argument("--b0-emg-shard", type=Path)
    parser.add_argument("--support-bank-shard", type=Path)
    parser.add_argument("--guard-version", choices=("legacy_ellipsoid", "phase_local_support_v1"),
                        default="legacy_ellipsoid")
    parser.add_argument("--wait-mode", choices=matrix.WAIT_MODES, default="full_wait",
                        action=matrix._WaitModeAction)
    parser.add_argument("--anchor-version", choices=matrix.ANCHOR_VERSIONS, default="entry_v0")
    parser.add_argument("--proposal-version", choices=("legacy_v0", "safety_constrained_v1"),
                        default="legacy_v0")
    parser.add_argument("--search-mode", choices=("admitted_only", "strict_v0", "staged_search_v1",
                                                  "repair_staged_v1"),
                        default="admitted_only")
    parser.add_argument("--stasis-cache", choices=("none", "verified_stasis_v1"), default="none")
    parser.add_argument("--physical-budget-horizon", type=int,
                        help="hold the last admission to this prespecified rollout count (default: logical budget)")
    parser.add_argument("--rounds", type=int, choices=range(1, 4), default=3)
    parser.add_argument("--proposer-backend", choices=("deterministic", "codex_cli"),
                        default="deterministic")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--carla-python", default="python3.8")
    parser.add_argument("--worker-python", default=sys.executable)
    parser.add_argument("--roots")
    parser.add_argument("--exclude-roots", help="pre-rollout root IDs, e.g. 16-19,52-55")
    parser.add_argument("--dry-run-replay", nargs="?", const=True, type=Path)
    args = parser.parse_args(argv)
    if bool(args.manifest_criticality_v1) != (args.partition == "dev_criticality"):
        parser.error("--manifest-criticality-v1 and --partition dev_criticality must be used together")
    if bool(args.b0_shards) != bool(args.b5_shards):
        parser.error("provide both --b0-shards and --b5-shards, or --b0-b5-shard")
    args.require_b0_emg |= bool(args.b0_emg_shard) or args.partition == "dev_criticality"
    if args.require_b0_emg and args.b0_shards and not args.b0_emg_shard:
        parser.error("separate shards with mandatory B0_emg require --b0-emg-shard")
    if args.require_cached_triggers and not args.corridor_triggers_cache:
        parser.error("--require-cached-triggers requires --corridor-triggers-cache")
    if args.lane_verifier_version is None:
        args.lane_verifier_version = "actual_v1" if args.library_version == "v3" else "legacy"
    if args.conditional_recovery is None:
        args.conditional_recovery = args.monitor_version == "predictive_v1"
    if args.dry_run_replay is True:
        args.dry_run_replay = (args.b0_b5_shard or args.b0_shards[0]).parent
    if args.dry_run_replay and args.proposer_backend != "deterministic":
        parser.error("replay requires the deterministic proposer")
    if args.physical_budget_horizon is not None and args.physical_budget_horizon <= 0:
        parser.error("the physical budget horizon must be positive")
    return args


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_digest(args):
    if args.b0_b5_shard:
        return _digest(args.b0_b5_shard)
    return canonical_digest({arm: [_digest(p) for p in paths]
                             for arm, paths in (("B0", args.b0_shards), ("B5", args.b5_shards))})


def _json(value):
    """Record veto scores and infinite regret without emitting invalid JSON."""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _json(asdict(value))
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _json(v) for k, v in value.items()}
    if isinstance(value, float) and not isfinite(value):
        return {float("inf"): "inf", -float("inf"): "-inf"}[value]
    return value


def _write(path, data):
    assert_no_forbidden_eval_path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_json(data), stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return path


def _sample_rows(row):
    family = row["root"]["family_uid"]
    root = str(row.get("root_id", row["root"].get("root_id", family)))
    for _, r in _entry_anchors(row["run"]["decisions"]):
        yield tree_guard.LeafGuardSample(root, ("tree",), r["node_path"],
                                        tuple(r["snapshot"][k] for k in DIMENSIONS), family)


def _fit_support(tree, samples, towns, library_version):
    compiled = compile_tree(tree, library_version=library_version)
    samples = list(samples)
    fits = tree_guard.fit_leaf_guards(
        samples, compiled=compiled, training_roots=towns, root_to_town=towns,
        covariance_mode="anchor", measurement_floor=ANCHOR_MEASUREMENT_FLOOR) if samples else {}
    leaves = {}
    for path in compiled.leaf_paths:
        fit = fits.get(path)
        families = fit.n_families if fit else 0
        town_count = fit.n_towns if fit else 0
        entry = leaves[path] = dict(
            status=fit.status.value if fit else "SHADOW_SPARSE",
            eligible=bool(fit and fit.eligible), n_families=families, n_towns=town_count,
            n_independent_roots=families, n_distinct_towns=town_count)
        if fit and fit.eligible:
            region = fit.region
            calibration = tree_guard.crossfit_leaf_radii(
                samples, compiled=compiled, leaf_id=path, training_roots=towns,
                covariance_mode="anchor", measurement_floor=ANCHOR_MEASUREMENT_FLOOR)
            entry.update(dimensions=DIMENSIONS, category=list(region.category),
                         center=list(region.center), covariance=region.covariance,
                         shrinkage=region.shrinkage, measurement_floor=ANCHOR_MEASUREMENT_FLOOR,
                         **calibration)
    return dict(tree_sha256=compiled.tree_sha256,
                compiled_bytecode_digest=compiled.compiled_bytecode_digest, leaves=leaves)


def _support_ok(tree, support, version):
    # A PASS-only leaf never needs authority to actuate.
    return all(support["leaves"][row[1]]["status"] == "ACTIVE_ELIGIBLE"
               for row in compile_tree(tree, library_version=version, upgrade_v2=version == "v3").bytecode
               if row[0] == "L" and any(row[2][:3]))


def _choose_anchor(decisions):
    """First actionable, history-ready leaf entry, before any maneuver owns control."""
    for i, r in _entry_anchors(decisions):
        if r.get("leaf_support_state") == "ACTIVE":
            return i
    return None


def choose_anchor_v2(decisions):
    """Retrospective diagnostic for Discover-48 parity, preferring a later full-bank opportunity."""
    approach = None
    for i, r in _entry_anchors(decisions):
        if r.get("leaf_support_state") != "ACTIVE" or r.get("library_complete", True) is not True:
            continue
        if approach is None and r["snapshot"].get("overlap_bp", 10001) <= 6000:
            approach = i
        immediate, wait = r.get("j_imm_full"), r.get("w_wait_full")
        if immediate is not None and wait is not None and immediate > wait + 1e-9:
            return i
    return approach


def _burden(base, motion, *, v_ref=None):
    """Normalize lost distance by cruise distance and control effort by elapsed time."""
    return matrix.telemetry.compute_legacy_profile_burden(
        base["motion"], motion, v_ref=matrix.fixtures.F08_EGO_SPEED if v_ref is None else v_ref)


def _reference_speed(root):
    return root.get("criticality_profile", {}).get("ego_speed_mps", matrix.fixtures.F08_EGO_SPEED)


def _same_contact_semantics(ref_trial, trial):
    """Compare contact roles and timing across native profiles and their JSON form."""
    ref, candidate = ref_trial.get("contact_profile"), trial.get("contact_profile")
    if ref is None or candidate is None:
        # Legacy shards retain role sets even when there is no contact clock.
        return ref is candidate and ref_trial.get("contacts") == trial.get("contacts")
    left, right = _json(ref), _json(candidate)
    fields = ("all_roles", "primary_roles", "first_tick", "first_tick_by_role", "window_roles")
    return (isinstance(left, dict) and isinstance(right, dict)
            and all(k in left and k in right and left[k] == right[k] for k in fields))


def _reconcile_post_emergency_physx_drift(base, ref_trial, trial, b0_coupling, direct, *,
                                         regime=None, v_ref=None):
    """Describe equivalent outcomes after a shared emergency without repairing coupling."""
    if direct.coupled_through_divergence is True:
        return direct, None
    if b0_coupling.coupled_through_divergence is not True or b0_coupling.diverged is not True:
        return direct, None
    t_emg = b0_coupling.first_divergence_tick
    if type(t_emg) is not int or t_emg < 0:
        return direct, None
    failure = direct.coupling_failure_tick
    if direct.reason != "observation_mismatch" or type(failure) is not int or failure <= t_emg:
        return direct, None

    ref_trace, trial_trace = ref_trial.get("trace") or [], trial.get("trace") or []
    for trace in (ref_trace, trial_trace):
        if (t_emg >= len(trace) or trace[t_emg].receipt.arbitration_reason != "visible_emergency"
                or any(step.receipt.arbitration_reason not in ("base", "visible_emergency") for step in trace)):
            return direct, None
    ref_vs_b0 = matrix._couple(base, ref_trial.copy())
    if (ref_vs_b0.coupled_through_divergence is not True or ref_vs_b0.diverged is not True
            or ref_vs_b0.first_divergence_tick != t_emg):
        return direct, None
    if (ref_trial.get("safe") is None or trial.get("safe") is None
            or bool(ref_trial["safe"]) is not bool(trial["safe"])
            or not _same_contact_semantics(ref_trial, trial)):
        return direct, None
    if regime in ("N", "R") and "motion" in ref_trial and "motion" in trial:
        options = {} if v_ref is None else {"v_ref": v_ref}
        delta = abs(_burden(base, ref_trial["motion"], **options) - _burden(base, trial["motion"], **options))
        if not isfinite(delta) or delta > 1e-4:
            return direct, None

    # Raw callback counts may differ. Each serialized receipt must still be
    # internally consistent before quoting it in a diagnostic.
    def contacts(row):
        profile = row.get("contact_profile")
        if isinstance(profile, dict):
            profile = ContactProfile.from_dict(profile)
        if profile is None:
            return dict(all_roles=sorted(row.get("contacts", ())))
        return dict(first_tick=profile.first_tick, first_tick_by_role=_json(profile.first_tick_by_role),
                    primary_roles=sorted(profile.primary_roles), event_count=profile.event_count)

    try:
        ref_contacts, trial_contacts = contacts(ref_trial), contacts(trial)
    except ValueError:
        return direct, None
    status = "POST_EMERGENCY_OUTCOME_EQUIVALENT"
    audit = dict(status=status, grants_admission_or_certification_authority=False,
                 b0_divergence_tick=t_emg, raw_failure_tick=failure, raw_reason=direct.reason,
                 safe=trial["safe"], ref_len=len(ref_trace), trial_len=len(trial_trace),
                 ref_contacts=ref_contacts, trial_contacts=trial_contacts)
    return EpisodeCouplingOutcome(False, False, None, failure, status), audit


def _name(key):
    return "/".join(key)


def _request_ids(outcomes, reference, constrained):
    """Select each residual once, with fixed lowest-root N/R sentinels per family."""
    wanted = {e.episode_id for e in outcomes if not e.safe or e.regime in ("N", "R") and e.burden > .05}
    if constrained:
        wins = {e.episode_id for e in outcomes if e.verified and e.safe
                and not reference[tuple(e.episode_id.split("/"))]["B0"]["safe"]}
        wanted.update(wins)
        families = {e.root_id for e in outcomes if e.regime in ("E", "E_R") and e.episode_id in wanted}
        matched = {}
        for e in sorted(outcomes, key=lambda e: int(e.episode_id.split("/")[0])):
            if e.root_id in families and e.regime in ("N", "R"):
                matched.setdefault((e.root_id, e.regime), e.episode_id)
        wanted.update(matched.values())
    return wanted


def _burden_summary(outcomes, vectors):
    """Use the formal panel's family weighting for both descriptive summaries."""
    indexed = {e.episode_id: e for e in outcomes}
    legacy, full = {}, {}
    for regime in ("N", "R"):
        legacy[regime] = tree_promotion._root_mean(indexed, lambda e: e.burden, regime)
        full[regime] = {
            component: tree_promotion._root_mean(
                indexed, lambda e: vectors[e.episode_id][component], regime)
            for component in next(iter(vectors.values()), {})}
    return legacy, full


def _verify_trajectory(root, run, metrics, partition, *, rescue_eligible=False, diagnostic_only=False):
    """Check the rollout clock before crediting execution, rescue or completion."""
    decisions = run["decisions"]
    count = len(decisions)
    dt = matrix.fixtures.DT
    # Decision index history_ticks is the first one outside the approach.
    history_ticks = ceil(root["prehistory_s"] / dt)
    claimed = (metrics.get("script_executed") or metrics.get("rescue_eligible")
               or run.get("rescue_eligible") or rescue_eligible)
    horizon = metrics.get("horizon_seconds")
    frames = run["timeline"].get("frames")
    if (count < 2 or type(metrics.get("completed")) is not bool
            or claimed and count <= history_ticks
            or metrics["completed"] and count < history_ticks + 87
            or type(metrics.get("ticks")) is not int or metrics["ticks"] != count
            or type(horizon) not in (float, int) or not isfinite(horizon) or horizon <= 0
            or abs((count - 1) * dt - horizon) > .15 + 1e-9
            or frames is not None and len(frames) != count
            or any(t["observation"]["decision_ns"] != i * 50_000_000 for i, t in enumerate(decisions))):
        raise ValueError(f"incomplete {partition} trajectory or inconsistent episode duration")
    config = run.get("config", {})
    measured = config.get("library_version") == "v3" or config.get("lane_verifier_version") == "actual_v1"
    if ((measured and not diagnostic_only) or "origin_frame" in run
            or any("frame" in d or "applied_frame" in d for d in decisions)):
        start = run["timeline"].get("observation_start_frame", decisions[0].get("frame"))
        matrix.validate_trajectory_frames(run, start, require_decision_frames=True)


def _dev_gate(parent, candidate, b0, *, b5, noncontact_failures, support_ok, panel_complete,
              qualify_t0=False, b0_emg=None, require_b0_emg=False, partition="discover", scope=None,
              require_repair_clocks=False):
    # Noncontact failures affect reference eligibility only. Preserve the raw
    # candidate for residuals, losses and comparisons against both references.
    if noncontact_failures:
        b0 = [replace(e, rescue_eligible=False) if e.episode_id in noncontact_failures else e for e in b0]
    options = dict(b5_rescue_ids=b5, support_ok=support_ok, panel_complete=panel_complete,
                   b0_emg_outcomes=b0_emg, partition=partition, scope=scope,
                   require_b0_emg=require_b0_emg or b0_emg is not None or partition == "dev_criticality")
    if qualify_t0:
        return tree_promotion.evaluate_t0_qualification(candidate, b0, **options)
    return tree_promotion.evaluate_dev_promotion(
        parent, candidate, b0, require_repair_clocks=require_repair_clocks, **options)


class DiscoverPanel:
    """The manifest fixes the denominator before any candidate is run."""

    partition = "discover"
    scope = None
    lane_verifier_version = "legacy"
    diagnostic_only = False

    def __init__(self, args):
        self.args = args
        self.version = args.library_version
        self.lane_verifier_version = getattr(args, "lane_verifier_version", "legacy")
        self.out = args.out_dir
        self.partition = getattr(args, "partition", "discover")
        if self.partition == "dev_criticality" and getattr(args, "manifest_criticality_v1", None):
            manifest = dev_criticality_v1.load_manifest_criticality_v1(
                args.manifest_criticality_v1, official_xmls=args.official_xmls)
        elif self.partition == "discover" and not getattr(args, "manifest_criticality_v1", None):
            manifest = dev_manifest_v2.load_manifest_v2(args.manifest_v2, official_xmls=args.official_xmls)
        else:
            raise ValueError("SEALED_WITNESS_VIOLATION: incompatible training manifest and partition")
        self.manifest_digest = manifest["sha256"]
        available = matrix._partition_roots(manifest, self.partition)
        # Geometry-free in-memory diagnostics have no measured CARLA clock.
        # Verified Criticality manifests always carry all three design fields.
        self.diagnostic_only = (self.partition == "dev_criticality" and "scenario_sha256" not in manifest
                                and all("route" not in r and "variant_uid" not in r for r in available))
        indices = matrix.parse_roots(args.roots or ":", len(available))
        self.excluded = set()
        if getattr(args, "exclude_roots", None):
            self.excluded = set(matrix.parse_roots(args.exclude_roots, max(r["root_id"] for r in available) + 1))
            if self.excluded - {r["root_id"] for r in available}:
                raise ValueError("excluded root outside training partition")
            indices = [i for i in indices if available[i]["root_id"] not in self.excluded]
            if not indices:
                raise ValueError("no training roots remain after exclusions")
        self.root_spec = ",".join(map(str, indices))
        self.scope = bank.DevelopmentScope.from_roots(
            (available[i] for i in indices), manifest_schema=manifest["schema"],
            manifest_sha256=self.manifest_digest, partition=self.partition,
            experiment_id=getattr(args, "experiment_id", None) or canonical_digest(
                [self.manifest_digest, sorted(indices)]), timing="exogenous", regime_set=REGIMES)
        self.roots = {str(r["root_id"]): r for r in available}
        self.keys = {(str(available[i]["root_id"]), r, "exogenous") for i in indices for r in REGIMES}
        self.towns = {str(available[i]["root_id"]): available[i]["town"] for i in indices}
        self.stack = None
        self.execution_options = None
        self.seal_digests = {}
        self.b0_emg = None
        self.emergency_reference = None
        self.support_bank = None
        self.support_bank_sha256 = None
        self.cost = 0
        self.reference_digest = _reference_digest(args)
        sources = args.b0_b5_shard or (*args.b0_shards, *args.b5_shards)
        self.reference = self._load(sources, {"B0", "B5"})
        self.b0 = []
        self.b5 = set()
        self.noncontact_failures = set()
        for key, pair in sorted(self.reference.items()):
            base = pair["B0"]
            # _load verified execution and tracking even for timeouts and lane exits.
            self.b0.append(tree_promotion.DevEpisodeOutcome(
                _name(key), base["family_uid"], key[1], base["safe"], verified=True,
                contact_profile=base.get("contact_profile"), rescue_eligible=base["rescue_eligible"]))
            if not base["safe"] and not base["rescue_eligible"]:
                self.noncontact_failures.add(_name(key))
            coupling = pair["B5"]["coupling"]
            if not coupling.coupled_through_divergence:
                raise ValueError("uncoupled frozen B5 reference")
            outcome = matrix._paired_outcome(key, pair, "B5")
            # Pre-clock Discover dry runs reproduce their historical role-only
            # ledger. Live and v3 evaluations require the causal B5 receipt.
            historical = (self.partition == "discover" and self.version in ("v1", "v2")
                          and getattr(args, "dry_run_replay", False) and base.get("contacts")
                          and base.get("contact_profile") is None and pair["B5"].get("contact_profile") is None
                          and outcome.win and outcome.rescue_eligible and not outcome.harm
                          and coupling.diverged and coupling.reason == "applied_divergence")
            if historical or (not self.diagnostic_only and outcome.b5_rescued
                              and coupling.precedes_contact(outcome.ref_first_contact_tick)):
                self.b5.add(_name(key))
            pair["B5"].pop("trace", None)
        if "B0_emg" in next(iter(self.reference.values())):
            if getattr(args, "b0_emg_shard", None):
                raise ValueError("duplicate combined and separate B0_emg references")
            self.emergency_digest = self.reference_digest
            self.emergency_reference = self.reference
        elif getattr(args, "b0_emg_shard", None):
            self.emergency_digest = _digest(args.b0_emg_shard)
            self.emergency_reference = self._load(args.b0_emg_shard, {"B0_emg"})
        elif getattr(args, "require_b0_emg", False) or self.partition == "dev_criticality":
            raise ValueError("missing_emergency_reference: B0_emg is mandatory for this experiment")
        if self.emergency_reference is not None:
            args.require_b0_emg = True
            self.b0_emg = []
            for key, pair in self.emergency_reference.items():
                base, emergency = self.reference[key]["B0"], pair["B0_emg"]
                if not matrix._couple(base, emergency.copy()).coupled_through_divergence:
                    raise ValueError("uncoupled frozen B0_emg reference")
                self.b0_emg.append(tree_promotion.DevEpisodeOutcome(
                    _name(key), base["family_uid"], key[1], emergency["safe"],
                    protected_harm=matrix._protected_harm(base, emergency),
                    contact_profile=emergency.get("contact_profile")))
        if getattr(args, "support_bank_shard", None):
            path = args.support_bank_shard
            assert_no_forbidden_eval_path(path)
            self.support_bank_sha256 = _digest(path)
            observations = []
            trials = self._load(path, {ARM}, observations=observations)
            self._verify_probe(trials)
            self.support_bank = observations

    def _bank_observations(self, row):
        """Keep pre-intervention observations only, independent of the tree being fitted."""
        run, root = row["run"], row["root"]
        decisions, config = run["decisions"], run["config"]
        stop = len(decisions)
        for i, tick in enumerate(decisions):
            r = tick["receipt"]
            if r["emergency_active"]:
                stop = min(stop, i)
            if (r["route_status"] != "PASS" or r["selected_contract_id"] is not None
                    or r["owner_leaf"] is not None or r["trigger_activate"]
                    or i < stop and any(matrix._control_diverged(r[k], r["u_base"])
                                        for k in ("u_selected", "u_applied"))):
                raise ValueError("shared support requires an intervention-free PASS probe")
        anchors = dict(_entry_anchors(decisions[:stop]))
        if anchors and (config["library_version"] != self.version
                        or config.get("lane_verifier_version", "legacy") != self.lane_verifier_version):
            # The unrestricted lattice (in particular vop500_bp) depends on the grid.
            # Replay the PASS worker on the bank's own history and applied feedback.
            path = self.out / "support_bank_pass.json"
            assert_no_forbidden_eval_path(path)
            document = dict(EMPTY_TREE, library_version=self.version) if self.version != "v1" else EMPTY_TREE
            if not path.exists():
                _write(path, document)
            if parse(path.read_bytes()) != document:
                raise ValueError("shared support replay tree must be PASS")
            worker = matrix._tree_worker()
            options = dict(config, tree_json_path=str(path), library_version=self.version)
            options["lane_verifier_version"] = self.lane_verifier_version
            worker.handle(dict(cmd="reset", episode_id="support", mode="contingency", config=options))
            for i, tick in enumerate(decisions[:max(anchors) + 1]):
                worker.handle(tick["observation"])
                replay = worker.handle(dict(cmd="feedback", applied=tick["receipt"]["u_applied"]))
                if i in anchors:
                    anchors[i] = replay
        for i, r in anchors.items():
            observation = decisions[i]["observation"]
            fresh = {p["sensor"] for p in observation["packets"] if p["capture_ns"] == observation["decision_ns"]}
            if ({"front", "speed", "rear"} <= fresh and r["bound"] and r["history_ready"]
                    and not r["emergency_active"] and all(k in r["snapshot"] for k in DIMENSIONS)):
                yield str(root["root_id"]), root["family_uid"], r["snapshot"], r["occluder_sign"]

    def _load(self, path, arms, *, tree=None, support=None, samples=None, anchors=None, observations=None):
        combined = arms == {"B0", "B5"} and not isinstance(path, tuple)
        allowed = arms | {"B0_emg"} if combined else arms
        paths = path if isinstance(path, tuple) else (path,)
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate reference shards")
        compiled = compile_tree(tree, library_version=self.version) if tree else None
        support_sha = support_digest = None
        if support:
            raw = support.read_bytes()
            support_sha = sha256(raw).hexdigest()
            support_digest = canonical_digest(matrix.decode_msg(raw))

        def observe(row):
            run, root = row["run"], row["root"]
            rid = str(row["root_id"])
            key = rid, row["regime"], row["timing"]
            if ("regimes" in row or row["regime"] not in REGIMES or row["timing"] != "exogenous"
                    or row["arm"] not in allowed or row["status"] != "PASS"
                    or root != self.roots.get(rid) or row["mechanism"] != root["mechanism"]
                    or run["source_manifest_digest"] != self.manifest_digest
                    or run["seed"] != matrix.fixtures.SEED + int(rid)
                    or run["prehistory_s"] != root["prehistory_s"]):
                raise ValueError("SEALED_WITNESS_VIOLATION: episode outside sealed Discover "
                                 "or scoped dev_criticality panel or failed attempt")
            if (run["follower_cohort"] not in matrix.FOLLOWER_COHORTS or any(
                    run["versions"].get(k, "").split("-")[0] != "0.9.15" for k in ("client", "server"))):
                raise ValueError("unknown follower cohort or incompatible CARLA version")
            metrics = row["metrics"]
            label = "Discover" if self.partition == "discover" else self.partition
            _verify_trajectory(root, run, metrics, label, rescue_eligible=row.get("rescue_eligible"),
                               diagnostic_only=self.diagnostic_only)
            if (metrics["script_executed"] is not True or not metrics["follower_tracking_ok"]
                    or not matrix._follower_tracking_ok(row["regime"], run["timeline"], metrics)
                    or row["safe"] != matrix._is_safe(metrics, run["collisions"])):
                raise ValueError(f"unverified {label} outcome")
            stack = (run["follower_cohort"], run["versions"], row["seal"]["sources"],
                     row["seal"]["code_commit"])
            if self.stack is None:
                self.stack = stack
            elif self.stack != stack:
                raise ValueError("stack differs from frozen B0/B5 shard")
            config = run["config"]
            if row["arm"] in (ARM, "B0_emg"):
                monitor = config.get("monitor_version", "legacy_v0")
                options = (monitor, config.get("conditional_recovery", monitor == "predictive_v1"))
                legacy_replay = self.args.dry_run_replay and "monitor_version" not in config and observations is None
                if (not legacy_replay and options != (self.args.monitor_version, self.args.conditional_recovery)
                        or self.execution_options is not None and self.execution_options != options):
                    raise ValueError("unbound monitor or recovery settings")
                self.execution_options = options
            source = compiled
            if observations is not None:
                version = config["library_version"]
                empty = EMPTY_TREE
                if version != "v1" and run["tree_sha256"] != tree_digest(empty):
                    empty = dict(empty, library_version=version)
                source = compile_tree(empty, library_version=version)
                if run["authority_mode"] != "DISCOVER_PRIOR_PROBE" or run.get("prior_sha256") is not None:
                    raise ValueError(f"expected an empty {label} PASS support bank")
            if not source:
                if config.get("action_consistent"):
                    raise ValueError("action-consistent comparator in frozen shard")
                return
            if (key not in self.keys or run["tree_sha256"] != source.tree_sha256
                    or run["compiled_bytecode_digest"] != source.compiled_bytecode_digest
                    or run["leaf_support_digest"] != support_digest
                    or config["library_version"] != source.library_version
                    or observations is None and config.get("lane_verifier_version", "legacy") != self.lane_verifier_version
                    or observations is None and config.get("wait_mode", "full_wait") != self.args.wait_mode
                    or config.get("discover_prior_probe", False) != (samples is not None or observations is not None)
                    or row["seal"]["settings"].get("leaf_support_sha256") != support_sha):
                raise ValueError(f"unexpected {label} tree, support, wait_mode, library or episode")
            decisions = run["decisions"]
            for tick in decisions:
                receipt = tick["receipt"]
                route = tree_runtime.route(source, receipt["snapshot"], receipt["occluder_sign"])
                if (receipt["node_path"], receipt["raw_route_status"], receipt["raw_mask"]) != (
                        route.path, route.status, route.mask):
                    raise ValueError("route disagrees with causal snapshot")
            if samples is not None:
                samples.extend(_sample_rows(row))
            if observations is not None:
                observations.extend(self._bank_observations(row))
            if anchors is not None:
                choose = {"causal_opportunity_v1": choose_anchor_v2,
                          "causal_stopping_v1": choose_anchor_causal}.get(self.args.anchor_version, _choose_anchor)
                index = choose(decisions)
                if index is not None:
                    anchors[key] = decisions[:index + 1]

        options = getattr(self, "args", None)
        legacy_replay = (self.partition == "discover" and self.version in ("v1", "v2")
                         and getattr(options, "dry_run_replay", False))

        def rows(shard):
            for row in matrix.iter_jsonl(shard):
                # Reject a sealed partition before interpreting any attempt metadata.
                if (row["root"].get("partition") != self.partition or any(
                        source.get("partition", self.partition) != self.partition for source in (row, row["run"]))):
                    raise ValueError("SEALED_WITNESS_VIOLATION: episode outside sealed Discover "
                                     "or scoped dev_criticality panel")
                if isinstance(path, tuple) and row["arm"] != ("B0" if shard in self.args.b0_shards else "B5"):
                    raise ValueError("unexpected arm in separate reference shard")
                if row["root_id"] in getattr(self, "excluded", ()):
                    if (row.get("root") != self.roots[str(row["root_id"])] or row.get("regime") not in REGIMES
                            or "probe" in row):
                        raise ValueError("SEALED_WITNESS_VIOLATION: invalid excluded reference")
                    continue
                # Early Discover recordings have a relative 20 Hz decision
                # clock but no CARLA frame origin. This suffices for an empty
                # event log only. observe() verifies the entire tick sequence.
                run = row["run"]
                if (legacy_replay and (options.require_b0_emg or row["arm"] == "B0_emg"
                                       or options.search_mode == "repair_staged_v1")
                        and row["metrics"].get("completed") is True
                        and run["collisions"] == [] and run["decisions"]
                        and "origin_frame" not in run and "observation_start_frame" not in run["timeline"]
                        and "first_collision_frame" not in run["timeline"]):
                    start = run["decisions"][0]["observation"]["decision_ns"] // 50_000_000
                    row = dict(row, run=dict(run, timeline=dict(run["timeline"], observation_start_frame=start)))
                yield row

        measured = self.version == "v3" or self.lane_verifier_version == "actual_v1"
        panels, seals, _, failures = matrix._load_panels(
            paths, on_row=observe, iter_rows=rows, retain_traces=combined,
            require_decision_frames=measured and not self.diagnostic_only, diagnostic_only=self.diagnostic_only)
        expected = allowed if combined and "B0_emg" in seals else arms
        if failures or any(set(panels.get(k, {})) != expected for k in self.keys):
            raise ValueError("incomplete Discover or dev_criticality matrix")
        if support is not None:
            self.policy_digest = seals[ARM].digest()
        if not compiled and observations is None:
            self.seal_digests.update({arm: seal.digest() for arm, seal in seals.items()})
        return {key: panels[key] for key in sorted(self.keys)}

    def run(self, stem, tree_path, *, support=None, requests=None):
        args = self.args
        path = (args.dry_run_replay or self.out) / (stem + ".jsonl")
        if args.dry_run_replay and not path.exists() and path.with_suffix(".jsonl.gz").exists():
            path = path.with_suffix(".jsonl.gz")
        assert_no_forbidden_eval_path(path)
        design = (["--manifest-criticality-v1", str(args.manifest_criticality_v1)]
                  if self.partition == "dev_criticality" else ["--manifest-v2", str(args.manifest_v2)])
        cmd = [args.carla_python, "-B", str(Path(matrix.__file__)), "--worker-python", args.worker_python,
               "--host", args.host, "--port", str(args.port), "--tm-port", str(args.tm_port),
               *design, "--partition", self.partition, "--official-xmls", *map(str, args.official_xmls),
               "--roots", getattr(self, "root_spec", args.roots or ":"),
               "--follower-cohort", self.stack[0], "--regimes", ",".join(REGIMES),
               "--timing-twins", "exogenous", "--library-version", self.version,
               "--anchor-version", args.anchor_version,
               "--lane-verifier-version", args.lane_verifier_version,
               "--monitor-version", args.monitor_version,
               "--conditional-recovery" if args.conditional_recovery else "--no-conditional-recovery",
               "--arms", ARM, "--tree-json", str(tree_path)]
        if args.corridor_triggers_cache:
            cmd += ["--corridor-triggers-cache", str(args.corridor_triggers_cache)]
        for flag in ("require_cached_triggers", "no_rendering_rollout", "include_lane_geometry"):
            if getattr(args, flag):
                cmd.append("--" + flag.replace("_", "-"))
        if args.wait_mode != "full_wait" or getattr(args, "wait_mode_explicit", False):
            cmd += ["--wait-mode", args.wait_mode]
        cmd += ["--leaf-support-json", str(support)] if support else ["--discover-prior-probe"]
        if requests:
            request = _write(self.out / (stem + "_request.json"),
                             dict(partition=self.partition, scope=self.scope, requests=requests))
            cmd += ["--continuation-request-json", str(request), "--continuation-out-jsonl", str(path)]
            self.cost += sum(len(r["policies"]) for r in requests)
        else:
            cmd += ["--out-jsonl", str(path)]
            for shard in args.b0_shards or [args.b0_b5_shard]:
                cmd += ["--t0-reference-jsonl", str(shard)]
            self.cost += len(self.keys)
        if not args.dry_run_replay:
            subprocess.run(cmd, check=True)
        return path

    def _verify_probe(self, trials):
        for key, panel in trials.items():
            coupling = matrix._couple(self.reference[key]["B0"], panel[ARM].copy())
            if not coupling.coupled_through_divergence:
                raise ValueError(f"uncoupled Discover probe: {key}")
            if getattr(self, "emergency_reference", None) is not None:
                direct = matrix._couple(self.emergency_reference[key]["B0_emg"], panel[ARM].copy())
                if not direct.coupled_through_divergence:
                    raise ValueError(f"uncoupled B0_emg vs Discover probe: {key}")

    def probe(self, stem, tree, tree_path):
        samples = []
        if getattr(self, "support_bank", None) is None:
            shard = self.run(stem + "_probe", tree_path)
            trials = self._load(shard, {ARM}, tree=tree, samples=samples)
            self._verify_probe(trials)
        else:
            compiled = compile_tree(tree, library_version=self.version)
            for rid, family, snapshot, sign in self.support_bank:
                leaf = tree_runtime.route(compiled, snapshot, sign)
                if leaf.status != "UNKNOWN":
                    samples.append(tree_guard.LeafGuardSample(
                        rid, ("tree",), leaf.path, tuple(snapshot[k] for k in DIMENSIONS), family))
        if self.args.guard_version == "phase_local_support_v1":
            return tree_guard.fit_phase_local_leaf_support(
                samples, compiled=compile_tree(tree, library_version=self.version),
                training_roots=self.towns, root_to_town=self.towns)
        return _fit_support(tree, samples, self.towns, self.version)

    def evaluate(self, stem, tree, tree_path, support, *, collect_anchors=False, parent_trials=None,
                 replay_shard=None):
        self.parent_coupling = {}
        self.emergency_coupling = {}
        self.post_emergency_physx_drift = {"parent_coupling": {}, "emergency_coupling": {}}
        anchors = {} if collect_anchors else None
        shard = replay_shard or self.run(stem, tree_path, support=support)
        if collect_anchors and self.args.stasis_cache == "verified_stasis_v1":
            self.raw_shards = {"incumbent": (shard, _digest(shard))}
        trials = self._load(shard, {ARM}, tree=tree, support=support, anchors=anchors)
        self.last_trials = {key: pair[ARM] for key, pair in trials.items()}
        outcomes, requests, skipped = [], [], []
        self.burden_vectors = {}
        self.no_actionable_anchors = []
        for key, panel in trials.items():
            episode_id = _name(key)
            base, trial = self.reference[key]["B0"], panel[ARM]
            v_ref = _reference_speed(getattr(self, "roots", {}).get(key[0], {}))
            # _couple consumes the right-hand trace. Retain it for independent
            # pairings, even if both policies diverged early from native B0.
            coupling = matrix._couple(base, trial.copy())
            verified = coupling.coupled_through_divergence

            def compare(ref_trial, label):
                direct = matrix._couple(ref_trial, trial.copy())
                result, audit = _reconcile_post_emergency_physx_drift(
                    base, ref_trial, trial, coupling, direct, regime=key[1], v_ref=v_ref)
                if audit is not None:
                    self.post_emergency_physx_drift[label][episode_id] = audit
                return result

            if parent_trials is not None:
                direct = compare(parent_trials[key], "parent_coupling")
                self.parent_coupling[episode_id] = direct
                verified &= direct.coupled_through_divergence
            if self.emergency_reference is not None:
                self.emergency_coupling[episode_id] = compare(
                    self.emergency_reference[key]["B0_emg"], "emergency_coupling")
                verified &= self.emergency_coupling[episode_id].coupled_through_divergence
            burden = _burden(base, trial["motion"], v_ref=v_ref) if key[1] in ("N", "R") else 0.
            if key[1] in ("N", "R"):
                self.burden_vectors[episode_id] = matrix.telemetry.compute_full_horizon_burden(
                    base["motion"], trial["motion"], v_ref=v_ref)
            # Preserve the direct native receipt when projecting physical traces
            # onto the DEV ledger. Legacy role-only dry runs have no such clock.
            clocks = {}
            if not self.diagnostic_only and (base.get("contact_profile") is not None
                                             or trial.get("contact_profile") is not None):
                clocks = dict(diverged=coupling.diverged, first_divergence_tick=coupling.first_divergence_tick,
                              first_divergence_applied_frame=coupling.first_divergence_applied_frame)
            outcome = tree_promotion.DevEpisodeOutcome(
                episode_id, base["family_uid"], key[1], trial["safe"],
                protected_harm=matrix._protected_harm(base, trial), contact_profile=trial.get("contact_profile"),
                verified=verified, burden=burden, **clocks,
                target_residual=float(not trial["safe"]) + burden)
            outcomes.append(outcome)
        if not collect_anchors:
            return outcomes, requests, skipped
        wanted = _request_ids(outcomes, self.reference, self.args.proposal_version == "safety_constrained_v1")
        for outcome in outcomes:
            if outcome.episode_id not in wanted:
                continue
            key = tuple(outcome.episode_id.split("/"))
            if not outcome.verified or key not in anchors:
                skipped.append(outcome.episode_id)
                if key not in anchors:
                    self.no_actionable_anchors.append(outcome.episode_id)
                continue
            prefix = anchors[key]
            requests.append(dict(
                partition=self.partition, scope=_json(self.scope), root_id=int(key[0]), regime=key[1], timing=key[2],
                anchor_version=getattr(self.args, "anchor_version", "entry_v0"),
                world_id=outcome.episode_id, anchor_tick=len(prefix) - 1,
                continuation_leaf_path=prefix[-1]["receipt"]["node_path"],
                anchor_trace_decisions=prefix, tree_sha256=tree_digest(tree),
                policies=bank.continuation_policies(self.version), library_version=self.version))
        return outcomes, requests, skipped

    def emergency_outcomes(self):
        if self.b0_emg is None:
            return None
        return [replace(e, verified=self.emergency_coupling[e.episode_id].coupled_through_divergence)
                for e in self.b0_emg]

    def gate(self, parent, candidate, support_ok, *, qualify_t0=False):
        args = getattr(self, "args", None)
        return _dev_gate(
            parent, candidate, self.b0, b5=self.b5, noncontact_failures=self.noncontact_failures,
            support_ok=support_ok, qualify_t0=qualify_t0, b0_emg=self.emergency_outcomes(),
            partition=self.partition, scope=self.scope,
            require_b0_emg=getattr(args, "require_b0_emg", False),
            require_repair_clocks=getattr(args, "search_mode", None) == "repair_staged_v1",
            panel_complete=len(parent) == len(candidate) == len(self.keys))

    def diagnose(self, k, tree_path, support, parent, requests, *, replay_shard=None):
        if not requests:
            return [], []
        for req in requests:
            if (req["partition"] != self.partition or req.get("scope") != _json(self.scope)
                    or req["regime"] not in REGIMES or req["timing"] != "exogenous" or "probe" in req):
                raise ValueError("SEALED_WITNESS_VIOLATION: request outside training scope")
        path = replay_shard or self.run(f"continuations_{k}", tree_path, support=support, requests=requests)
        if getattr(self, "raw_shards", None):
            self.raw_shards["continuations"] = (path, _digest(path))
        current = {e.episode_id: e for e in parent}
        anchors = {req["world_id"]: req for req in requests}
        policies = bank.continuation_policies(self.version)
        compiled = compile_tree(parse(tree_path.read_bytes()), library_version=self.version,
                                allow_priority=False)
        compiled_bank = {p: compile_tree(dict(schema="hegel-tree/1", root=dict(
            leaf=bank.continuation_action(p, self.version))), library_version=self.version) for p in policies}
        records, features, seen = defaultdict(dict), {}, set()
        for row in matrix.iter_jsonl(path):
            world_id, policy = row["world_id"], row["policy"]
            anchor = anchors.get(world_id)
            legacy = (self.partition == "discover" and self.version != "v3" and "scope" not in row
                      and getattr(getattr(self, "args", None), "dry_run_replay", False))
            if (anchor is None or row["partition"] != self.partition or "regimes" in row or "probe" in row
                    or not legacy and row.get("scope") != _json(self.scope)
                    or "anchor_version" in row and row["anchor_version"] != anchor.get("anchor_version")
                    or row["regime"] not in REGIMES
                    or row["tree_sha256"] != compiled.tree_sha256
                    or row["source_manifest_digest"] != self.manifest_digest
                    or row["scenario_id"] != anchor["root_id"]
                    or (row["follower_cohort"], row["versions"]) != self.stack[:2]
                    or row["timeline"].get("follower_cohort", "irreversible_legacy") != self.stack[0]
                    or row["root_id"] != current[world_id].root_id or policy not in policies
                    or (world_id, policy) in seen or any(row[key] != anchor[key] for key in (
                        "regime", "timing", "tree_sha256", "anchor_tick", "library_version"))):
                raise ValueError("SEALED_WITNESS_VIOLATION: continuation outside requested training panel")
            seen.add((world_id, policy))
            index = row["anchor_tick"]
            prefix, branch = anchor["anchor_trace_decisions"], row["branch_trace"]
            rid = str(anchor["root_id"])
            root = self.roots[rid]
            run = dict(decisions=branch, timeline=row["timeline"], prehistory_s=root["prehistory_s"])
            label = "Discover" if self.partition == "discover" else self.partition
            _verify_trajectory(root, run, row["metrics"], f"{label} continuation",
                               rescue_eligible=row.get("rescue_eligible"))
            receipt = prefix[index]["receipt"]
            matrix._trace(branch, ARM, None, anchor["tree_sha256"], wait_mode=receipt.get("wait_mode", "full_wait"))
            target = receipt["node_path"]
            digest = bank.verify_common_prefix(prefix, branch, index)
            if (row["prefix_digest"] != digest or len(branch) <= index
                    or branch[index]["receipt"]["node_path"] != target
                    or branch[index]["receipt"]["continuation_policy"] != policy
                    or branch[index]["receipt"]["observation_digest"] != receipt["observation_digest"]
                    or any(prefix[i]["receipt"]["trace_digest"] != branch[i]["receipt"]["trace_digest"]
                           for i in range(index))
                    or any(tick["receipt"]["support_digest"] != receipt["support_digest"]
                           or any(tick["receipt"][k] != receipt[k] for k in matrix._TREE_AUTHORITY_FIELDS)
                           or tick["receipt"]["discover_prior_probe"] is not False
                           or tick["receipt"]["continuation_policy"] != matrix._branch_policy_at(
                               tick["receipt"], i, index, target, policy)
                           for i, tick in enumerate(branch))):
                raise ValueError("unverified branch prefix, observation or applied policy")
            for tick in branch[index:]:
                measured = tick["receipt"]
                snapshot, sign = measured["snapshot"], measured["occluder_sign"]
                leaf = tree_runtime.route(compiled, snapshot, sign)
                action = (leaf if leaf.status == "UNKNOWN" or leaf.path != target else
                          tree_runtime.route(compiled_bank[policy], snapshot, sign))
                effective = (measured["route_status"], measured["mask"])
                expected = (action.status, action.mask)
                if (measured["node_path"] != leaf.path
                        or (measured["raw_route_status"], measured["raw_mask"]) != expected
                        or (effective != expected and not matrix._unsupported_request(measured))):
                    raise ValueError("branch mask disagrees with requested bank action")
            if row["metrics"]["follower_tracking_ok"] and not matrix._follower_tracking_ok(
                    row["regime"], row["timeline"], row["metrics"]):
                raise ValueError("invalid follower tracking in branch evidence")
            outcome = matrix._continuation_outcome(
                row["safe"], row["metrics"], row["collisions"], anchor_receipt=branch[index]["receipt"])
            if "continuation_leaf_path" in row or self.execution_options[0] == "predictive_v1":
                telemetry = matrix._continuation_telemetry(branch, index, target, outcome, policy)
                if "wait_mode" not in receipt:
                    # A complete legacy record predates the ownership counters.
                    added = bank.summarize_continuation_execution(branch, index, target, policy)
                    if not row.keys() & added.keys():
                        telemetry = {k: v for k, v in telemetry.items() if k not in added}
                if any(k not in row or row[k] != v for k, v in telemetry.items()):
                    raise ValueError("branch execution telemetry disagrees with measured trace")
            record = bank.ContinuationRecord(world_id, row["root_id"], index, digest, policy, **outcome)
            if any(row[key] != value for key, value in asdict(record).items()):
                raise ValueError("reported branch result disagrees with measured outcome")
            # Use exactly the same benign burden on both sides of the Class A comparison.
            if record.status == bank.FEASIBLE and row["regime"] in ("N", "R"):
                base = self.reference[rid, row["regime"], row["timing"]]["B0"]
                motion = matrix.telemetry.reference_motion(run)
                record = replace(record, loss=record.loss + _burden(base, motion, v_ref=_reference_speed(root)))
            records[world_id][policy] = record
            incumbent = current[world_id]
            info = features.setdefault(world_id, dict(
                group_key=(anchor["tree_sha256"], receipt["node_path"]), snapshot=receipt["snapshot"],
                partition=self.partition, scope=_json(self.scope), regime=row["regime"], library_version=self.version,
                current_loss=incumbent.residual, incumbent_safe=incumbent.safe, family_id=incumbent.root_id,
                policy_safe={}, policy_new_harm={}))
            info["policy_safe"][policy] = row["safe"]
            if incumbent.contact_profile is not None:
                comparison = compare_contact_profiles(
                    incumbent.contact_profile, extract_contact_profile(dict(row, decisions=branch)),
                    ref_safe=incumbent.safe, cand_safe=row["safe"])
                info["policy_new_harm"][policy] = comparison.full_horizon_regression
            elif self.args.proposal_version == "safety_constrained_v1":
                raise ValueError("constrained proposals require clocked incumbent contacts")
            else:
                # Legacy unclocked rows cannot substantiate a contact comparison.
                info["policy_new_harm"][policy] = bool(row["collisions"]) or (incumbent.safe and not row["safe"])
        if len(seen) != len(requests) * len(policies):
            raise ValueError("missing continuation branches")
        groups = defaultdict(list)
        evidence = []
        for world_id, outcomes in sorted(records.items()):
            first = outcomes[policies[0]]
            entry = dict(world_id=world_id, root_id=first.root_id, anchor_tick=first.anchor_tick,
                         prefix_digest=first.prefix_digest, **features[world_id],
                         records=[asdict(outcomes[p]) for p in policies])
            groups[entry["group_key"][1]].append(entry)
            evidence.append(entry)
        ancestors = _ancestor_features_by_leaf(compiled)
        diagnoses = [_diagnose_group(path, rows, self.version, ancestors, return_bundle=True,
                                     proposal_mode=self.args.proposal_version)
                     for path, rows in sorted(groups.items())]
        return diagnoses, evidence


def _ancestor_features_by_leaf(compiled):
    return {path: {row[2] for row in compiled.bytecode if row[0] == "P" and path.startswith(row[1])}
            for path in compiled.leaf_paths}


def _diagnose_group(path, evidence, version, ancestor_features_by_leaf=None, *, return_bundle=False,
                    proposal_mode="legacy_v0"):
    """Rebuild the same typed, prefix-bound worlds at diagnosis and proposal time."""
    worlds = []
    for row in evidence:
        scope = bank.DevelopmentScope.from_dict(row["scope"]) if row.get("scope") is not None else None
        bank._require_discover(row["partition"], scope, regimes=(row["regime"],))
        if scope is not None and "family_uid" in row:
            scope.assert_family_allowed(row["family_uid"])
        if "regimes" in row or "probe" in row or row["library_version"] != version:
            raise ValueError("unbound residual witness")
        records = {r["policy"]: bank.ContinuationRecord(**r) for r in row["records"]}
        if not records or len(records) != len(row["records"]):
            raise ValueError("expected distinct continuation records")
        first = next(iter(records.values()))
        world = bank.ContinuationWorld(
            row["world_id"], row.get("root_id", first.root_id), row.get("anchor_tick", first.anchor_tick),
            row.get("prefix_digest", first.prefix_digest), row["group_key"], {}, records,
            partition=row["partition"], scope=scope, regime=row["regime"], library_version=version,
            current_loss=row["current_loss"])
        snapshot = row.get("snapshot")
        revision = world.to_revision_world(features=snapshot, twin_id=canonical_digest([world.prefix_digest, snapshot]))
        worlds.append(replace(revision, incumbent_safe=row.get("incumbent_safe"), policy_safe=row.get("policy_safe"),
                              policy_new_harm=row.get("policy_new_harm"), family_id=row.get("family_id")))
    v1_missing = v2_feasible = None
    if version == "v2":
        v1_missing, v2_feasible = tree_revision.matched_v2_evidence(worlds)
    bundle = tree_revision.diagnose_leaf_bundle(
        path, worlds, library_version=version, v1_missing=v1_missing, v2_feasible_worlds=v2_feasible,
        ancestor_features_by_leaf=ancestor_features_by_leaf, proposal_mode=proposal_mode)
    if return_bundle or bundle.repairable_diagnosis is not None:
        return bundle
    return bundle.primary_diagnosis


def _measured_patch(parent, witness, worlds, version):
    """Choose a measured replacement, or minimize worst regret on each side of a split."""
    patch = dict(schema="tree-patch/1", parent=parent, target=witness.leaf_path,
                 evidence=witness.evidence_digest)
    if version != "v1":
        patch["library_version"] = version
    if witness.replacement_policy:
        return dict(patch, op="REPLACE", action=bank.continuation_action(witness.replacement_policy, version))
    test = tree_proposer._witness(witness, version)["test"]

    def best(side):
        rows = [w["records"] for w in worlds if (w["snapshot"][test["feature"]] >= test["ge"]) == side]
        losses = [{r["policy"]: r["loss"] for r in records if r["status"] == bank.FEASIBLE}
                  for records in rows]
        shared = set.intersection(*({r["policy"] for r in records if r["acceptable"]} for records in rows))
        if not shared:
            return None
        policy = min(shared, key=lambda p: (max(row[p] - min(row.values()) for row in losses), p))
        return bank.continuation_action(policy, version)

    no, yes = best(False), best(True)
    if not no or not yes:
        return {}  # No acceptable measured split. Charge the rejected attempt.
    return dict(patch, op="SPLIT", test=test, no=no, yes=yes)


class _MeasuredBackend:
    """Keep the measured actions local and use the native Scheme A validator."""

    def bind(self, parent, witness, worlds, version, evidence_digest):
        self.patch = _measured_patch(parent, witness, worlds, version)
        if self.patch:
            self.patch["evidence"] = evidence_digest
        return canonical_digest(self.patch)

    def __call__(self, prompt):
        return json.dumps(self.patch)


def _proposer(args):
    budget = tree_proposer.ProposerBudget(max_rounds=args.rounds, max_accepted_per_round=1)
    if args.proposer_backend == "codex_cli":
        from run_offline_t0_synthesis import _codex_cli, MODEL
        return tree_proposer.SchemeAProposer(_codex_cli, model_id=MODEL, budget=budget)
    return tree_proposer.SchemeAProposer(_MeasuredBackend(), model_id="deterministic", budget=budget)


def _propose(proposer, tree, diagnoses, evidence, version, proposal_mode="legacy_v0"):
    """Authorize exactly one authenticated A/B witness per proposal."""
    classes = tree_revision.ResidualClass
    witnesses = []
    for diagnosis in diagnoses:
        witness = diagnosis.actionable if isinstance(diagnosis, tree_revision.DiagnosisBundle) else diagnosis
        if witness and witness.residual_class in (classes.CLASS_A_REPLACE, classes.CLASS_B_SPLIT):
            witnesses.append((diagnosis, witness))
    measured = isinstance(proposer.llm_callable, _MeasuredBackend)
    if measured:
        proposer.llm_callable.untried = len(witnesses)
    if not witnesses:
        return None
    compiled = compile_tree(tree, library_version=version, allow_priority=False)
    ancestors = _ancestor_features_by_leaf(compiled)
    rejected = set()
    limit = proposer.budget.max_candidates_per_slot
    for i in range(len(witnesses) if measured else limit):
        if proposer.exhausted or len(rejected) >= limit:
            break
        diagnosis, witness = witnesses[i % len(witnesses)]
        path = witness.leaf_path
        bound = [w for w in evidence if w["group_key"] == (compiled.tree_sha256, path)]
        if path not in compiled.leaf_paths or not bound:
            raise ValueError("unbound residual witness")
        bundle = _diagnose_group(path, bound, version, ancestors, return_bundle=True, proposal_mode=proposal_mode)
        if (diagnosis not in (bundle, bundle.primary_diagnosis)
                or witness != bundle.actionable or witness.witness_world_ids != bundle.repairable_world_ids):
            raise ValueError("unbound residual witness")
        # The subset selects measured actions only. Its authority still depends
        # on the original leaf evidence, including every C and D world.
        selected = [w for w in bound if w["world_id"] in witness.witness_world_ids]
        binding = dict(witness=_json(witness), evidence=bound)
        if isinstance(diagnosis, tree_revision.DiagnosisBundle):
            binding.update(complete_leaf_evidence_digest=bundle.all_worlds_digest,
                           diagnostic_partition=_json(bundle), selected_witness_subset=witness.witness_world_ids)
        digest = canonical_digest(binding)
        authorized, proof = witness, witness.evidence_digest
        if isinstance(diagnosis, tree_revision.DiagnosisBundle):
            # Bind the actual patch to the full experiment while projecting
            # only a count, class and permitted test into the proposer prompt.
            proof = digest
            authorized = dict(tree_proposer._witness(witness, version), partition=witness.partition,
                              regimes=witness.regimes, scope=witness.scope, evidence_digest=proof)
        if measured:
            patch_digest = proposer.llm_callable.bind(compiled.tree_sha256, witness, selected, version, proof)
            proposer.llm_callable.untried -= 1
            if patch_digest in rejected:
                continue
        proposal = proposer.propose(tree, allowed_evidence={proof}, witnesses=[authorized],
                                    library_version=version)
        proposer.provenance[-1]["bound_evidence_sha256"] = digest
        if proposal is not None:
            compile_tree(proposal, library_version=version, allow_priority=False)
            return proposal
        if measured:
            rejected.add(patch_digest)
    # Scheme A normally closes a slot on acceptance or after its last retry.
    # Close a partially used deterministic slot without charging duplicate edits.
    if measured and proposer._attempt:
        proposer._slots += 1
        proposer._attempt = 0
    return None


def _ledger(entry):
    report = dict(**_json(entry), b5_retention=entry.b5_retention,
                  retained_b5_rescue_ids=sorted(entry.retained_b5_rescue_ids),
                  safety_score=entry.safety_score(), S_balanced=entry.balanced_safety_score())
    if not entry.evidence_errors:
        report.pop("evidence_errors")
    return report


def _protocol(args):
    return dict(guard_version=args.guard_version, wait_mode=args.wait_mode,
                anchor_version=args.anchor_version, proposal_version=args.proposal_version,
                require_b0_emg=args.require_b0_emg, lane_verifier_version=args.lane_verifier_version,
                include_lane_geometry=args.include_lane_geometry, no_rendering_rollout=args.no_rendering_rollout,
                require_cached_triggers=args.require_cached_triggers,
                search_mode=args.search_mode, stasis_cache=args.stasis_cache)


def _cache_key(args, panel, tree_sha256, support_sha256, request_digest, policy_digest):
    """Bind semantic inputs only. Numbered artifact paths do not identify an experiment."""
    package = Path(tree_promotion.__file__).parent
    sources = {path.name: _digest(path) for path in (
        *package.glob("*.py"), Path(matrix.__file__), Path(matrix.fixtures.__file__), Path(__file__))}
    return canonical_digest(dict(
        schema="development-cache/1", manifest=panel.manifest_digest, scope=_json(panel.scope),
        triggers=_digest(args.corridor_triggers_cache) if args.corridor_triggers_cache else None,
        root_ids=sorted({int(rid) for rid, _, _ in panel.keys}), episodes=sorted(panel.keys),
        reference=panel.reference_digest, emergency_reference=getattr(panel, "emergency_digest", None),
        reference_seals=panel.seal_digests, support_bank=getattr(panel, "support_bank_sha256", None),
        tree=tree_sha256, support=support_sha256, library=args.library_version,
        monitor=args.monitor_version, recovery=args.conditional_recovery, execution_options=panel.execution_options,
        follower=panel.stack[0], carla=panel.stack[1], collector_sources=panel.stack[2], commit=panel.stack[3],
        evaluator_sources=sources, requests=request_digest, policy_settings=policy_digest,
        explicit_wait=getattr(args, "wait_mode_explicit", False),
        proposer=args.proposer_backend, rounds=args.rounds, replay=bool(args.dry_run_replay),
        bank=bank.continuation_policies(args.library_version), **_protocol(args)))


def _proposal_state(proposer):
    return dict(slots=proposer._slots, attempt=proposer._attempt, total_patches=proposer.total_patches,
                budget=asdict(proposer.budget), history=canonical_digest(proposer.provenance),
                untried_authorized_patches=getattr(proposer.llm_callable, "untried", None))


def _replay_paths(cache, args, panel, proposer, tree, support_path):
    """A change of inputs is a miss. Corrupt evidence is an error."""
    if (not cache or args.proposer_backend != "deterministic" or args.stasis_cache != "verified_stasis_v1"
            or cache["status"] != "NO_ADMISSIBLE_PROPOSAL"
            or cache["proposal_state"]["untried_authorized_patches"] != 0
            or cache["proposal_state"] != _proposal_state(proposer)):
        return {}
    tree_sha, support_sha = tree_digest(tree), _digest(support_path)
    if (tree_sha != cache["parent_sha256"] or support_sha != cache["parent_support_sha256"]
            or _cache_key(args, panel, tree_sha, support_sha, cache["request_digest"],
                          cache["incumbent_policy_digest"]) != cache["cache_key"]):
        return {}
    paths = {}
    for name, (path, expected) in cache["shards"].items():
        assert_no_forbidden_eval_path(path)
        if _digest(path) != expected:
            raise ValueError(f"stasis raw shard digest mismatch for {path.name}")
        paths[name] = path
    return paths


def _discover_evidence(k, args, panel, proposer, tree, tree_path, support_path, cache):
    """Verify the incumbent and every continuation before considering an edit."""
    if _digest(tree_path) != tree_digest(tree):
        raise ValueError("active Discover tree file changed before verification")
    enabled = args.stasis_cache == "verified_stasis_v1" and args.proposer_backend == "deterministic"
    paths = _replay_paths(cache, args, panel, proposer, tree, support_path)
    replay = bool(paths)
    source_round = cache["source_round"] if replay else k
    parent, requests, skipped = panel.evaluate(
        f"incumbent_{source_round}", tree, tree_path, support_path, collect_anchors=True,
        **({"replay_shard": paths["incumbent"]} if replay else {}))
    ledger = dict(round=k, partition=panel.partition, scope=panel.scope,
                  parent_sha256=tree_digest(tree), parent_support_sha256=_digest(support_path),
                  incumbent=parent, incumbent_policy_digest=panel.policy_digest,
                  b0=panel.b0, noncontact_failures=panel.noncontact_failures,
                  incumbent_b0_emg=panel.emergency_outcomes(), skipped_residuals=skipped,
                  incumbent_emergency_coupling=panel.emergency_coupling,
                  incumbent_post_emergency_physx_drift=getattr(panel, "post_emergency_physx_drift", {}),
                  no_actionable_anchors=getattr(panel, "no_actionable_anchors", []),
                  status="NO_ADMISSIBLE_PROPOSAL", search_advancement=None,
                  execution_mode="VERIFIED_STASIS_REPLAY" if replay else
                  "DRY_RUN_REPLAY" if args.dry_run_replay else "LIVE",
                  new_independent_evidence=not replay and not args.dry_run_replay)
    if k == 0:
        ledger["qualification_budget"] = panel.cost
    if enabled:
        request_digest = canonical_digest(sorted((r["world_id"], canonical_digest(r)) for r in requests))
        key = _cache_key(args, panel, ledger["parent_sha256"], ledger["parent_support_sha256"],
                         request_digest, panel.policy_digest)
        ledger.update(request_digest=request_digest, cache_key=key, source_round=source_round)
        if replay and (key != cache["cache_key"] or bool(requests) != ("continuations" in paths)):
            raise ValueError("stasis incumbent policy or continuation requests changed on replay")
    diagnostics = {"replay_shard": paths["continuations"]} if "continuations" in paths else {}
    diagnoses, evidence = panel.diagnose(source_round, tree_path, support_path, parent, requests, **diagnostics)
    # Replay the exact deterministic attempt without consuming an additional proposal slot.
    active = deepcopy(cache["before"]) if replay else proposer
    before = deepcopy(active) if enabled and not replay else None
    start = len(active.provenance)
    candidate = _propose(active, tree, diagnoses, evidence, args.library_version, args.proposal_version)
    ledger.update(diagnoses=diagnoses, evidence=evidence, proposals=active.provenance[start:])
    if not enabled:
        return ledger, candidate, None

    digests = {name: digest for name, (_, digest) in panel.raw_shards.items()}
    ledger.update(raw_shard_sha256=digests, proposal_state=_proposal_state(active),
                  evidence_digest=canonical_digest(_json([
                      parent, ledger["incumbent_b0_emg"], skipped, ledger["no_actionable_anchors"],
                      diagnoses, evidence, panel.burden_vectors])))
    if replay:
        if candidate is not None or any(cache[field] != ledger[field] for field in (
                "raw_shard_sha256", "evidence_digest", "proposal_state")):
            raise ValueError("stasis evidence or deterministic proposal changed on replay")
        panel.cost += len(panel.keys) + sum(len(r["policies"]) for r in requests)
        return ledger, None, cache
    if candidate is not None or ledger["proposal_state"]["untried_authorized_patches"] != 0:
        return ledger, candidate, None
    binding = {field: ledger[field] for field in (
        "source_round", "status", "parent_sha256", "parent_support_sha256", "incumbent_policy_digest",
        "request_digest", "cache_key", "raw_shard_sha256", "evidence_digest", "proposal_state")}
    return ledger, None, dict(binding, before=before, shards=panel.raw_shards)


def run_loop(args):
    for path in (args.init_tree_json, args.manifest_v2, args.manifest_criticality_v1,
                 args.b0_b5_shard, *(args.b0_shards or ()), *(args.b5_shards or ()),
                 args.b0_emg_shard, args.support_bank_shard, args.corridor_triggers_cache,
                 args.out_dir, args.dry_run_replay):
        if path is not None:
            assert_no_forbidden_eval_path(path)
    for xml in args.official_xmls:
        assert_official_xml_path(xml)
    tree = parse(args.init_tree_json.read_bytes())
    version = args.library_version
    if compile_tree(tree, allow_priority=False).library_version != version:
        raise ValueError("initial tree and library version disagree")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = DiscoverPanel(args)
    proposer = _proposer(args)
    tree_path = _write(panel.out / "T_0.json", tree)
    support = panel.probe("T_0", tree, tree_path)
    support_path = _write(panel.out / "leaf_support_0.json", support)
    curve, search_curve, rounds, advancements = [], [], [], []
    physical, saved = [0], [0]
    physical_admissions = [(0, 0.)]
    cache = stasis_from = None
    # Search can start from a tree that never qualifies for deployment.
    admitted = dict(admitted_status="B0_FALLBACK", admitted_round=None, admitted_tree=None,
                    admitted_support=None, admitted_policy_digest=panel.seal_digests["B0"],
                    parent_seal_digest=None)
    admitted_curve = [(0, 0.)]
    balanced_scores = []
    admitted_wins = frozenset()
    first_admission = None
    rejected = unsafe = 0

    def admit(index, entry, budget):
        nonlocal admitted_wins, first_admission
        # Keep the parent of the admitted snapshot even if later search rounds advance.
        admitted.update(admitted_status=entry.status.value, admitted_round=index,
                        admitted_tree=tree, admitted_support=support, admitted_policy_digest=panel.policy_digest,
                        parent_seal_digest=ledger["incumbent_policy_digest"])
        admitted_wins = entry.vs_b0.wins
        if first_admission is None:
            first_admission = budget
        admitted_curve.append((budget, entry.balanced_safety_score()))
        physical_admissions.append((budget - saved[-1], entry.balanced_safety_score()))

    for k in range(args.rounds):
        if k and _digest(support_path) != ledger["support_sha256"]:
            raise ValueError("active Discover support file changed between rounds")
        ledger, candidate, cache = _discover_evidence(
            k, args, panel, proposer, tree, tree_path, support_path, cache)
        parent = ledger["incumbent"]
        parent_trials = panel.last_trials
        baseline = panel.gate(parent, parent, _support_ok(tree, support, version), qualify_t0=k == 0)
        active = baseline
        legacy, full = _burden_summary(parent, getattr(panel, "burden_vectors", {}))
        ledger.update(incumbent_vs_b0=baseline.vs_b0, incumbent_vs_b0_emg=baseline.vs_b0_emg,
                      burden_legacy_v1={"incumbent": legacy}, full_horizon_burden={"incumbent": full},
                      skipped_reasons={w: "NO_ACTIONABLE_ANCHOR" for w in ledger["no_actionable_anchors"]})
        if k == 0:
            curve.append((0, baseline.safety_score()))
            search_curve.append((0, tree_promotion.compute_primary_search_score(baseline)))
            ledger.update(t0_qualification=_ledger(baseline))
            if baseline.status == tree_promotion.PromotionStatus.QUALIFIED_T0:
                admit(0, baseline, ledger["qualification_budget"])
            balanced_scores.append(admitted_curve[-1][1])
        if candidate is not None:
            stem = f"candidate_{k}"
            candidate_path = _write(panel.out / (stem + ".json"), candidate)
            fitted = panel.probe(stem, candidate, candidate_path)
            fitted_path = _write(panel.out / (stem + "_support.json"), fitted)
            trial, _, _ = panel.evaluate(stem, candidate, candidate_path, fitted_path,
                                         parent_trials=parent_trials)
            supported = _support_ok(candidate, fitted, version)
            verdict = panel.gate(parent, trial, supported)
            legacy, full = _burden_summary(trial, getattr(panel, "burden_vectors", {}))
            ledger["burden_legacy_v1"]["candidate"] = legacy
            ledger["full_horizon_burden"]["candidate"] = full
            search = None
            if args.search_mode in ("staged_search_v1", "repair_staged_v1"):
                advance = (tree_promotion.evaluate_repair_advancement if args.search_mode == "repair_staged_v1"
                           else tree_promotion.evaluate_search_advancement)
                search = advance(
                    parent, trial, panel.b0, b5_rescue_ids=panel.b5,
                    b0_emg_outcomes=panel.emergency_outcomes(), support_ok=supported,
                    require_b0_emg=(args.require_b0_emg or panel.b0_emg is not None
                                    or panel.partition == "dev_criticality"),
                    partition=panel.partition, scope=panel.scope,
                    panel_complete=(len(parent) == len(trial) == len(panel.keys)
                                    and (args.search_mode != "repair_staged_v1"
                                         or "unverified_emergency_pair" not in baseline.failed_gates)))
                # Match the formal gate's exclusion of non-contact B0 failures from rescue credit.
                search = replace(search, vs_b0=verdict.vs_b0)
                ledger["search_advancement"] = _ledger(search)
            ledger.update(candidate_sha256=tree_digest(candidate), candidate=trial,
                          candidate_support_sha256=_digest(fitted_path), policy_digest=panel.policy_digest,
                          parent_coupling=panel.parent_coupling, b0_emg=panel.emergency_outcomes(),
                          emergency_coupling=panel.emergency_coupling,
                          post_emergency_physx_drift=getattr(panel, "post_emergency_physx_drift", {}),
                          promotion=_ledger(verdict), status=verdict.status.value)
            if (verdict.status == tree_promotion.PromotionStatus.ADMITTED_FOR_DEV
                    and not verdict.vs_b0.protected_harms):
                tree, support, active = candidate, fitted, verdict
                admit(k + 1, verdict, panel.cost)
            else:
                rejected += 1
                unsafe += int(bool(verdict.vs_b0.protected_harms or verdict.vs_parent.protected_harms
                                   or verdict.lost_protected_wins))
                if search and search.status in (tree_promotion.PromotionStatus.SEARCH_CANDIDATE,
                                                tree_promotion.PromotionStatus.REPAIR_ONLY):
                    tree, support, active = candidate, fitted, search
                    ledger["status"] = search.status.value
        advancements.append(ledger["search_advancement"])
        tree_path = _write(panel.out / f"T_{k + 1}.json", tree)
        support_path = _write(panel.out / f"leaf_support_{k + 1}.json", support)
        score = active.safety_score()
        curve.append((panel.cost, score))
        search_curve.append((panel.cost, tree_promotion.compute_primary_search_score(active)))
        if args.search_mode != "repair_staged_v1" and admitted_curve[-1][0] < panel.cost:
            admitted_curve.append((panel.cost, admitted_curve[-1][1]))
        balanced_scores.append(admitted_curve[-1][1])
        if ledger["execution_mode"] == "VERIFIED_STASIS_REPLAY":
            if stasis_from is None:
                stasis_from = ledger["source_round"]
            physical.append(physical[-1])
        else:
            physical.append(panel.cost - saved[-1])
        saved.append(panel.cost - physical[-1])
        horizon = panel.cost if args.physical_budget_horizon is None else args.physical_budget_horizon
        if horizon < physical[-1]:
            raise ValueError("physical budget horizon must cover executed rollouts")
        summary = dict(
            tree_sha256=tree_digest(tree), search_tree_sha256=tree_digest(tree), search_tree=tree,
            search_support=support, unresolved_secondary_harm_count=len(active.vs_b0.secondary_harms),
            first_full_admission_budget=first_admission, time_to_first_admission=first_admission,
            cumulative_unsafe_proposals=unsafe, rejected_revisions=rejected,
            budget_schema=BUDGET_SCHEMA, stasis_from_round=stasis_from, physical_budget_horizon=horizon,
            AULC_physical=tree_promotion.compute_admitted_aulc(physical_admissions, final_budget=horizon),
            physical_admitted_curve=physical_admissions,
            AULC_admitted=tree_promotion.compute_admitted_aulc(admitted_curve, final_budget=panel.cost),
            AULC=tree_promotion.compute_aulc(curve, normalize=True),
            AULC_search_primary_v1=tree_promotion.compute_aulc(search_curve, normalize=True),
            search_primary_curve=search_curve, **admitted)
        ledger.update(support_sha256=_digest(support_path), cumulative_rollouts=panel.cost,
                      physical_rollouts=physical[-1], new_physical_rollouts=physical[-1] - physical[-2],
                      cache_saved_rollouts=saved[-1], V_k=score, S_balanced_k=balanced_scores[-1],
                      **_protocol(args), **summary)
        path = _write(panel.out / f"round_{k}.json", ledger)
        rounds.append(dict(round=k, status=ledger["status"], file=path.name, sha256=_digest(path)))
    if _reference_digest(args) != panel.reference_digest:
        raise ValueError("frozen reference shard changed during refinement")
    if args.b0_emg_shard and _digest(args.b0_emg_shard) != panel.emergency_digest:
        raise ValueError("frozen emergency reference changed during refinement")
    if args.support_bank_shard and _digest(args.support_bank_shard) != panel.support_bank_sha256:
        raise ValueError("frozen support bank changed during refinement")
    eligible = {e.episode_id for e in panel.b0 if not e.safe} - panel.noncontact_failures
    result = dict(arm_name=args.arm_name, partition=panel.partition, scope=panel.scope, regimes=REGIMES,
                  timing="exogenous", excluded_root_ids=sorted(getattr(panel, "excluded", ())),
                  follower_cohort=panel.stack[0], carla_versions=panel.stack[1],
                  sources_sha256=canonical_digest(panel.stack[2]), code_commit=panel.stack[3],
                  orchestrator_sha256=_digest(Path(__file__)), proposer_budget=asdict(proposer.budget),
                  library_version=version, proposer_backend=args.proposer_backend, rounds=rounds,
                  dry_run_replay=bool(args.dry_run_replay), manifest_sha256=panel.manifest_digest,
                  b0_b5_sha256=panel.reference_digest, b5_rescue_ids=sorted(panel.b5),
                  b0_seal_digest=panel.seal_digests["B0"], b5_seal_digest=panel.seal_digests["B5"],
                  monitor_version=panel.execution_options[0], conditional_recovery=panel.execution_options[1],
                  leaf_support_sha256=_digest(support_path), search_advancement=advancements,
                  support_bank_sha256=getattr(panel, "support_bank_sha256", None),
                  V_k=[s for _, s in curve], cumulative_rollouts=[n for n, _ in curve],
                  physical_rollouts=physical, cache_saved_rollouts=saved,
                  S_balanced_k=balanced_scores, admitted_curve=admitted_curve,
                  improved_upon_b0=balanced_scores[-1] > 0,
                  final_admitted_rescue_rate=len(admitted_wins & eligible) / len(eligible) if eligible else None,
                  **_protocol(args), **summary)
    result[panel.partition + "_root_ids"] = sorted({int(rid) for rid, _, _ in panel.keys})
    if hasattr(panel, "emergency_digest"):
        result.update(b0_emg_seal_digest=panel.seal_digests["B0_emg"], b0_emg_sha256=panel.emergency_digest)
    _write(panel.out / "ledger.json", result)
    return _json(result)


def main(argv=None):
    print(json.dumps(run_loop(parse_args(argv)), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
